// Zstandard decoder (RFC 8878), with dictionaries (section 5).
//
//   zstd_decode(dst, cap, src, len) -> decoded bytes, or a negative error.
//       Decodes every frame of src in order into dst: Zstandard frames
//       (magic 0xFD2FB528) are appended, skippable frames (magic
//       0x184D2A50..0x184D2A5F, section 3.1.2) are skipped.  An empty src
//       decodes to 0 bytes.  Frames naming a dictionary fail with -9.
//       Frame-parallel: when src holds at least two Zstandard frames that
//       all state their Frame_Content_Size (as zstd_encode's jobs do),
//       totalling @ZSTD_DEC_PAR_MIN to cap bytes, a pass over the frame
//       and block headers places every frame's output, and
//       work.parallel_for decodes the frames independently (each on its
//       CPU's workspace, from the dictionary for zstd_decompress_dict)
//       into its own Frame_Content_Size bytes.  When any frame fails (or
//       decodes to another size than it states) the serial decoder runs
//       over the whole input and reports the error it would have, so
//       results never depend on the path.  Anything else (one frame, no
//       sizes, truncation, a caller that may not block) decodes serially.
//       Measured (test_zstd_par_bench, level 3, decode of the job frames,
//       method in guest/layout/libpar.mlir; speedup = serial / parallel time
//       by input size): 2M 1.03, 4M 0.12, 8M 1.01, 16M 2.83. Crossover, the
//       cutoff: 8 MiB (@ZSTD_DEC_PAR_MIN).
//   zstd_decompress_dict(dst, cap, src, len, dict, dlen) -> decoded bytes,
//       or a negative error.  Like zstd_decode with the dictionary
//       dict[0, dlen) (dlen 0: none): a formatted dictionary (magic
//       0xEC30A437, Dictionary_ID, entropy tables, repeat offsets, content)
//       or raw content (anything else, libzstd's ZSTD_dct_auto).  Every
//       frame starts from it: its content precedes the frame's output and
//       matches may reach anywhere into it (as libzstd's decoder allows,
//       beyond Window_Size), and a formatted dictionary's Huffman and FSE
//       tables and repeat offsets are the frame's initial previous tables
//       (Treeless literals, Repeat mode) and rep1..3.  A frame's nonzero
//       Dictionary_ID must equal the formatted dictionary's (-9 otherwise,
//       also for raw content, libzstd's dictionary_wrong); a frame without
//       one uses the dictionary as given.
//   zstd_dict_parse(dict, dlen, rep) -> content offset (0 for raw content)
//       or -11 / -7.  Validates dict as zstd_decompress_dict does and
//       stores the repeat offsets it starts frames with (1, 4, 8 for raw
//       content) to the i64 rep[0..2]; used by the encoder (zstdenc.mlir).
//
// Errors: -1 output exceeds cap, -2 input truncated, -3 malformed frame or
// block header (unknown magic, reserved Frame_Header_Descriptor bit or
// Symbol_Compression_Modes bits, block type 3, Block_Size or decoded block
// larger than Block_Maximum_Size, Window_Descriptor above 2^31 (libzstd's
// 64-bit window limit), Frame_Content_Size mismatch), -4 invalid entropy
// table description (FSE accuracy above the limit, probabilities not
// summing to the table size, symbol beyond the alphabet, Huffman weights not
// completing a code of at most 11 bits, treeless literals or repeat mode
// without a previous table), -5 corrupt entropy bitstream (missing padding
// marker, stream not consumed exactly, jump table larger than the streams,
// literal length beyond the decoded literals, zero offset, extra data after
// a zero-sequence section), -6 match offset before the start of the frame's
// output and the dictionary content, -7 out of memory, -8 content checksum
// mismatch, -9 nonzero Dictionary_ID other than the dictionary's (or no
// dictionary), -11 malformed formatted dictionary (invalid Huffman or FSE
// table description, fewer than 12 bytes of repeat offsets, a repeat
// offset 0 or beyond the content size, libzstd's ZSTD_loadDEntropy).
//
// Format (RFC 8878 section numbers): frame header 3.1.1.1 (all
// Frame_Header_Descriptor combinations, Window_Descriptor, Dictionary_ID of
// 0/1/2/4 bytes, Frame_Content_Size of 0/1/2/4/8 bytes with the 2-byte form
// offset by 256); blocks 3.1.1.2 (raw, RLE, compressed; Block_Maximum_Size =
// min(Window_Size, 128 KiB), Window_Size = Frame_Content_Size for
// single-segment frames); literals 3.1.1.3.1 (raw, RLE, Huffman with 1 or 4
// streams and the 6-byte jump table, treeless reusing the frame's previous
// Huffman table); Huffman tree description 4.2.1 (direct 4-bit weights or
// FSE-compressed weights at accuracy <= 6 with two interleaved states, last
// weight completing the power of two); sequences 3.1.1.3.2 (count with the
// 0x7F00 long form, Predefined / RLE / FSE_Compressed / Repeat modes, the
// default distributions of 3.1.1.3.2.2, LL/ML/OF codes of 3.1.1.3.2.1.1,
// offset codes up to 31); FSE table description and decoding table 4.1.1
// (accuracy limits LL 9, ML 9, OF 8, "less than 1" probabilities,
// repeat-zero flags); sequence execution 3.1.1.4 and repeat offsets 3.1.1.5
// (literal-length-zero shift, Offset_Value 3 -> Repeated_Offset1 - 1);
// Content_Checksum 3.1.1 (low 32 bits of XXH64 seed 0 via hash/xxh64).
// Decoding-table construction, bit-reader semantics (padding marker, reads
// past the start of a stream count as overflow) and the Huffman-weight
// termination rule follow the reference decoder (zstd lib/common/
// entropy_common.c FSE_readNCount, fse_decompress.c FSE_buildDTable and
// FSE_decompress_usingDTable, bitstream.h BIT_reloadDStream,
// lib/decompress/huf_decompress.c HUF_readStats, zstd_decompress_block.c
// ZSTD_decodeSequence); a stream must end exactly on its first bit.
//
// Decoding: backward bit streams are read through a 64-bit container that
// is reloaded from the stream end towards its start.  Huffman literals use
// one lookup per symbol in a 2048-entry table indexed by the next 11 bits
// ({symbol, length}, codes shorter than 11 bits replicated), four symbols
// per container reload; the four streams of a 4-stream section advance in
// lockstep (HUF_decompress4X1: four independent dependency chains).  FSE tables store {baseline, extra bits, state
// bits, next-state base} per state so a sequence costs three table loads;
// the predefined distributions' tables are built at build time (`r0-gen
// tables`, @ZSTD_PREDEF_LL/OF/ML) and Predefined mode only points at them.
// With 16 bytes of slack before cap, literals and matches with offset >=
// 16 are copied 16 bytes per step, shorter offsets spread the pattern over
// 8 bytes and copy 8 per step (ZSTD_overlapCopy8); without the slack,
// memcpy or bytewise; a match reaching before the frame copies its
// dictionary part with one memcpy.  Measured by test_codec_seq_bench (64
// KiB chunks of word text, one CPU of a loaded host): levels 1 / 3 / 19
// 267 / 275 / 296 -> 361 / 399 / 406 MB/s.  A formatted dictionary is parsed once per call and its
// tables rebuilt at each frame start (the dictionary is read in place, never
// copied).  Time O(len + output + 2^11 per Huffman table + table sizes per
// FSE table); space O(1) beyond a 145 KiB work area (decoding tables and one
// block of literals): this CPU's cached decoder workspace (codecws.mlir,
// @CWS_ZDEC), taken per call and given back on every path.
module {
  llvm.func @codec_ws_get(i64, i64) -> !llvm.ptr
  llvm.func @sched_may_block() -> i1
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @codec_ws_put(i64, !llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @xxh64(!llvm.ptr, i64, i64) -> i64

  // Literals_Length and Match_Length codes: baseline and extra bits
  // (RFC 8878 3.1.1.3.2.1.1), and the decoding tables of the predefined
  // distributions (3.1.1.3.2.2), built by `r0-gen tables`.
  llvm.mlir.global external constant @ZSTD_LL_BASE() : !llvm.array<36 x i32>
  llvm.mlir.global external constant @ZSTD_LL_BITS() : !llvm.array<36 x i8>
  llvm.mlir.global external constant @ZSTD_ML_BASE() : !llvm.array<53 x i32>
  llvm.mlir.global external constant @ZSTD_ML_BITS() : !llvm.array<53 x i8>
  llvm.mlir.global external constant @ZSTD_PREDEF_LL() : !llvm.array<64 x i64>
  llvm.mlir.global external constant @ZSTD_PREDEF_OF() : !llvm.array<32 x i64>
  llvm.mlir.global external constant @ZSTD_PREDEF_ML() : !llvm.array<64 x i64>
  // ZSTD_overlapCopy8's source adjustments for distances 0..7.
  llvm.mlir.global internal constant @OVL_INC(dense<[0, 1, 2, 1, 4, 4, 4, 4]> : tensor<8xi8>) {addr_space = 0 : i32} : !llvm.array<8 x i8>
  llvm.mlir.global internal constant @OVL_DEC(dense<[8, 8, 8, 7, 8, 9, 10, 11]> : tensor<8xi8>) {addr_space = 0 : i32} : !llvm.array<8 x i8>

  // Work area: layout.struct @zstd_dws (guest/layout/zstd.mlir) holds the
  // decoding tables, the frame context and the literal buffer.  FSE entry:
  // baseline | extra bits << 32 | state bits << 40 | next-state base << 48.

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
  func.func private @st16(%p: !llvm.ptr, %i: i64, %v: i64) {
    %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i16
    %t = arith.trunci %v : i64 to i16
    llvm.store %t, %a : i16, !llvm.ptr
    return
  }
  func.func private @ld32s(%p: !llvm.ptr, %i: i64) -> i64 {
    %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %v = llvm.load %a : !llvm.ptr -> i32
    %r = arith.extsi %v : i32 to i64
    return %r : i64
  }
  func.func private @st32(%p: !llvm.ptr, %i: i64, %v: i64) {
    %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %t = arith.trunci %v : i64 to i32
    llvm.store %t, %a : i32, !llvm.ptr
    return
  }
  func.func private @ld64(%p: !llvm.ptr, %i: i64) -> i64 {
    %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %a : !llvm.ptr -> i64
    return %v : i64
  }
  func.func private @st64(%p: !llvm.ptr, %i: i64, %v: i64) {
    %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %v, %a : i64, !llvm.ptr
    return
  }
  // Unaligned 8-byte load/store at byte offset off.
  func.func private @ldu64(%p: !llvm.ptr, %off: i64) -> i64 {
    %a = llvm.getelementptr %p[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v = llvm.load %a {alignment = 1 : i64} : !llvm.ptr -> i64
    return %v : i64
  }
  func.func private @stu64(%p: !llvm.ptr, %off: i64, %v: i64) {
    %a = llvm.getelementptr %p[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.store %v, %a {alignment = 1 : i64} : i64, !llvm.ptr
    return
  }
  // Little-endian value of the n (<= 8) bytes at p[i].
  func.func private @le(%p: !llvm.ptr, %i: i64, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %v = scf.for %k = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %j = arith.addi %i, %k : i64
      %b = func.call @ld8(%p, %j) : (!llvm.ptr, i64) -> i64
      %sh = arith.muli %k, %c8 : i64
      %x = arith.shli %b, %sh : i64
      %acc1 = arith.ori %acc, %x : i64
      scf.yield %acc1 : i64
    }
    return %v : i64
  }
  // Copies n bytes in 16-byte steps (one unaligned SSE load and store
  // each); reads and writes up to 15 bytes past n; d - s >= 16 or s and d
  // in different buffers.
  func.func private @wild(%d: !llvm.ptr, %s: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c16 = arith.constant 16 : i64
    scf.for %k = %c0 to %n step %c16 : i64 {
      %dk = llvm.getelementptr %d[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %sk = llvm.getelementptr %s[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %v = llvm.load %sk {alignment = 1 : i64} : !llvm.ptr -> vector<2xi64>
      llvm.store %v, %dk {alignment = 1 : i64} : vector<2xi64>, !llvm.ptr
    }
    return
  }

  // ---- backward bit reader (RFC 8878 4.1, zstd bitstream.h) ---------------
  //
  // State (ptr, cont, cons): cont holds the 8 stream bytes at ptr (or the
  // whole stream, zero-extended, when it is shorter than 8 bytes); cons
  // counts the bits of cont already consumed from its top.  The stream is
  // exactly consumed when ptr = 0 and cons = 64; cons > 64 is overflow.

  // Initial state of the stream s[0, n), skipping the padding up to and
  // including the highest set bit of the last byte; cons = -1 when n = 0 or
  // the last byte is 0.
  func.func private @br_init(%s: !llvm.ptr, %n: i64) -> (i64, i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c63 = arith.constant 63 : i64
    %cm1 = arith.constant -1 : i64
    %empty = arith.cmpi sle, %n, %c0 : i64
    %r:3 = scf.if %empty -> (i64, i64, i64) {
      scf.yield %c0, %c0, %cm1 : i64, i64, i64
    } else {
      %li = arith.subi %n, %c1 : i64
      %last = func.call @ld8(%s, %li) : (!llvm.ptr, i64) -> i64
      %zero = arith.cmpi eq, %last, %c0 : i64
      %r2:3 = scf.if %zero -> (i64, i64, i64) {
        scf.yield %c0, %c0, %cm1 : i64, i64, i64
      } else {
        %lz = math.ctlz %last : i64
        %hb = arith.subi %c63, %lz : i64
        %pad = arith.subi %c8, %hb : i64
        %big = arith.cmpi sge, %n, %c8 : i64
        %r3:3 = scf.if %big -> (i64, i64, i64) {
          %p = arith.subi %n, %c8 : i64
          %w = func.call @ldu64(%s, %p) : (!llvm.ptr, i64) -> i64
          scf.yield %p, %w, %pad : i64, i64, i64
        } else {
          %w = func.call @le(%s, %c0, %n) : (!llvm.ptr, i64, i64) -> i64
          %miss = arith.subi %c8, %n : i64
          %mb = arith.muli %miss, %c8 : i64
          %cons = arith.addi %mb, %pad : i64
          scf.yield %c0, %w, %cons : i64, i64, i64
        }
        scf.yield %r3#0, %r3#1, %r3#2 : i64, i64, i64
      }
      scf.yield %r2#0, %r2#1, %r2#2 : i64, i64, i64
    }
    return %r#0, %r#1, %r#2 : i64, i64, i64
  }

  // Moves the container towards the stream start by the whole bytes
  // consumed (never before byte 0); no-op after overflow or for streams
  // shorter than 8 bytes.
  func.func private @br_reload(%s: !llvm.ptr, %n: i64, %ptr: i64, %cont: i64, %cons: i64) -> (i64, i64, i64) {
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %c64 = arith.constant 64 : i64
    %inb = arith.cmpi sle, %cons, %c64 : i64
    %big = arith.cmpi sge, %n, %c8 : i64
    %go = arith.andi %inb, %big : i1
    %r:3 = scf.if %go -> (i64, i64, i64) {
      %nb0 = arith.shrui %cons, %c3 : i64
      %nb = arith.minui %nb0, %ptr : i64
      %p1 = arith.subi %ptr, %nb : i64
      %used = arith.shli %nb, %c3 : i64
      %k1 = arith.subi %cons, %used : i64
      %w = func.call @ldu64(%s, %p1) : (!llvm.ptr, i64) -> i64
      scf.yield %p1, %w, %k1 : i64, i64, i64
    } else {
      scf.yield %ptr, %cont, %cons : i64, i64, i64
    }
    return %r#0, %r#1, %r#2 : i64, i64, i64
  }

  // The next n (0..56) bits below the cons consumed ones (garbage, but
  // defined, after overflow).
  func.func private @br_bits(%cont: i64, %cons: i64, %n: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c63 = arith.constant 63 : i64
    %sh = arith.andi %cons, %c63 : i64
    %a = arith.shli %cont, %sh : i64
    %b = arith.shrui %a, %c1 : i64
    %k0 = arith.subi %c63, %n : i64
    %k = arith.andi %k0, %c63 : i64
    %v = arith.shrui %b, %k : i64
    return %v : i64
  }

  func.func private @br_done(%ptr: i64, %cons: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c64 = arith.constant 64 : i64
    %a = arith.cmpi eq, %ptr, %c0 : i64
    %b = arith.cmpi eq, %cons, %c64 : i64
    %r = arith.andi %a, %b : i1
    return %r : i1
  }

  // ---- FSE (RFC 8878 4.1) -------------------------------------------------

  // n (<= 16) bits at bit offset bp of the forward stream s[0, lim), LSB
  // first; bytes at or past lim read as zero.
  func.func private @fwd_bits(%s: !llvm.ptr, %lim: i64, %bp: i64, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %b = arith.shrui %bp, %c3 : i64
    %v = scf.for %k = %c0 to %c3 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %i = arith.addi %b, %k : i64
      %in = arith.cmpi slt, %i, %lim : i64
      %byte = scf.if %in -> (i64) {
        %x = func.call @ld8(%s, %i) : (!llvm.ptr, i64) -> i64
        scf.yield %x : i64
      } else {
        scf.yield %c0 : i64
      }
      %sh = arith.muli %k, %c8 : i64
      %y = arith.shli %byte, %sh : i64
      %acc1 = arith.ori %acc, %y : i64
      scf.yield %acc1 : i64
    }
    %o = arith.andi %bp, %c7 : i64
    %t = arith.shrui %v, %o : i64
    %one = arith.shli %c1, %n : i64
    %m = arith.subi %one, %c1 : i64
    %r = arith.andi %t, %m : i64
    return %r : i64
  }

  // Parses the FSE table description (4.1.1) at s[0, lim) into the i32
  // normalized counts norm[0, nsym).  Returns (bytes used, accuracy log,
  // nsym); bytes used is -4 for an invalid description (accuracy above
  // maxlog, symbol above maxsym, probabilities not summing to 2^log) or -2
  // when the description runs past lim.
  func.func private @fse_ncount(%s: !llvm.ptr, %lim: i64, %norm: !llvm.ptr, %maxsym: i64, %maxlog: i64) -> (i64, i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c7 = arith.constant 7 : i64
    %cm2 = arith.constant -2 : i64
    %cm4 = arith.constant -4 : i64
    %true = arith.constant true
    %false = arith.constant false
    %lo = func.call @fwd_bits(%s, %lim, %c0, %c4) : (!llvm.ptr, i64, i64, i64) -> i64
    %lg = arith.addi %lo, %c5 : i64
    %toobig = arith.cmpi ugt, %lg, %maxlog : i64
    %res:3 = scf.if %toobig -> (i64, i64, i64) {
      scf.yield %cm4, %c0, %c0 : i64, i64, i64
    } else {
      %size = arith.shli %c1, %lg : i64
      %rem0 = arith.addi %size, %c1 : i64
      %nb0 = arith.addi %lg, %c1 : i64
      %fin:7 = scf.while (%bp = %c4, %rem = %rem0, %thr = %size, %nb = %nb0, %cn = %c0, %prev0 = %false, %err = %c0)
          : (i64, i64, i64, i64, i64, i1, i64) -> (i64, i64, i64, i64, i64, i1, i64) {
        %ok = arith.cmpi eq, %err, %c0 : i64
        %more = arith.cmpi sgt, %rem, %c1 : i64
        %room = arith.cmpi sle, %cn, %maxsym : i64
        %g1 = arith.andi %ok, %more : i1
        %go = arith.andi %g1, %room : i1
        scf.condition(%go) %bp, %rem, %thr, %nb, %cn, %prev0, %err : i64, i64, i64, i64, i64, i1, i64
      } do {
      ^bb0(%wbp: i64, %wrem: i64, %wthr: i64, %wnb: i64, %wcn: i64, %wprev: i1, %werr: i64):
        // After a zero probability: 2-bit repeat flags, 3 meaning "3 more
        // zeros and another flag".
        %z:2 = scf.if %wprev -> (i64, i64) {
          %zr:3 = scf.while (%zbp = %wbp, %zn = %wcn, %zgo = %true) : (i64, i64, i1) -> (i64, i64, i1) {
            scf.condition(%zgo) %zbp, %zn, %zgo : i64, i64, i1
          } do {
          ^bb0(%ybp: i64, %yn: i64, %ygo: i1):
            %f = func.call @fwd_bits(%s, %lim, %ybp, %c2) : (!llvm.ptr, i64, i64, i64) -> i64
            %ybp1 = arith.addi %ybp, %c2 : i64
            %yn1 = arith.addi %yn, %f : i64
            %three = arith.cmpi eq, %f, %c3 : i64
            %fits = arith.cmpi sle, %yn1, %maxsym : i64
            %again = arith.andi %three, %fits : i1
            scf.yield %ybp1, %yn1, %again : i64, i64, i1
          }
          scf.yield %zr#0, %zr#1 : i64, i64
        } else {
          scf.yield %wbp, %wcn : i64, i64
        }
        %over = arith.cmpi sgt, %z#1, %maxsym : i64
        %next:7 = scf.if %over -> (i64, i64, i64, i64, i64, i1, i64) {
          scf.yield %z#0, %wrem, %wthr, %wnb, %z#1, %false, %cm4 : i64, i64, i64, i64, i64, i1, i64
        } else {
          scf.for %zi = %wcn to %z#1 step %c1 : i64 {
            func.call @st32(%norm, %zi, %c0) : (!llvm.ptr, i64, i64) -> ()
          }
          // Values below mx take nb-1 bits, the others nb bits.
          %t2 = arith.shli %wthr, %c1 : i64
          %t2m = arith.subi %t2, %c1 : i64
          %mx = arith.subi %t2m, %wrem : i64
          %nbm = arith.subi %wnb, %c1 : i64
          %low = func.call @fwd_bits(%s, %lim, %z#0, %nbm) : (!llvm.ptr, i64, i64, i64) -> i64
          %isl = arith.cmpi slt, %low, %mx : i64
          %cv:2 = scf.if %isl -> (i64, i64) {
            scf.yield %low, %nbm : i64, i64
          } else {
            %full = func.call @fwd_bits(%s, %lim, %z#0, %wnb) : (!llvm.ptr, i64, i64, i64) -> i64
            %hi = arith.cmpi sge, %full, %wthr : i64
            %adj = arith.subi %full, %mx : i64
            %val = arith.select %hi, %adj, %full : i64
            scf.yield %val, %wnb : i64, i64
          }
          %bp2 = arith.addi %z#0, %cv#1 : i64
          %cnt = arith.subi %cv#0, %c1 : i64
          %neg = arith.cmpi slt, %cnt, %c0 : i64
          %ncnt = arith.subi %c0, %cnt : i64
          %abs = arith.select %neg, %ncnt, %cnt : i64
          %rem2 = arith.subi %wrem, %abs : i64
          func.call @st32(%norm, %z#1, %cnt) : (!llvm.ptr, i64, i64) -> ()
          %cn2 = arith.addi %z#1, %c1 : i64
          %p0 = arith.cmpi eq, %cnt, %c0 : i64
          %sh:2 = scf.while (%sthr = %wthr, %snb = %wnb) : (i64, i64) -> (i64, i64) {
            %lt = arith.cmpi slt, %rem2, %sthr : i64
            scf.condition(%lt) %sthr, %snb : i64, i64
          } do {
          ^bb0(%xthr: i64, %xnb: i64):
            %xthr1 = arith.shrui %xthr, %c1 : i64
            %xnb1 = arith.subi %xnb, %c1 : i64
            scf.yield %xthr1, %xnb1 : i64, i64
          }
          scf.yield %bp2, %rem2, %sh#0, %sh#1, %cn2, %p0, %c0 : i64, i64, i64, i64, i64, i1, i64
        }
        scf.yield %next#0, %next#1, %next#2, %next#3, %next#4, %next#5, %next#6 : i64, i64, i64, i64, i64, i1, i64
      }
      %failed = arith.cmpi ne, %fin#6, %c0 : i64
      %unbal = arith.cmpi ne, %fin#1, %c1 : i64
      %bp7 = arith.addi %fin#0, %c7 : i64
      %used = arith.shrui %bp7, %c3 : i64
      %past = arith.cmpi sgt, %used, %lim : i64
      %e1 = arith.select %past, %cm2, %used : i64
      %e2 = arith.select %unbal, %cm4, %e1 : i64
      %e3 = arith.select %failed, %fin#6, %e2 : i64
      scf.yield %e3, %lg, %fin#4 : i64, i64, i64
    }
    return %res#0, %res#1, %res#2 : i64, i64, i64
  }

  // (baseline, extra bits) of symbol s for table kind 0 LL, 1 OF, 2 ML,
  // 3 plain symbols.
  func.func private @sym_info(%kind: i64, %s: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %isll = arith.cmpi eq, %kind, %c0 : i64
    %r:2 = scf.if %isll -> (i64, i64) {
      %gb = llvm.mlir.addressof @ZSTD_LL_BASE : !llvm.ptr
      %gx = llvm.mlir.addressof @ZSTD_LL_BITS : !llvm.ptr
      %b = func.call @ld32s(%gb, %s) : (!llvm.ptr, i64) -> i64
      %x = func.call @ld8(%gx, %s) : (!llvm.ptr, i64) -> i64
      scf.yield %b, %x : i64, i64
    } else {
      %isof = arith.cmpi eq, %kind, %c1 : i64
      %r2:2 = scf.if %isof -> (i64, i64) {
        %b = arith.shli %c1, %s : i64
        scf.yield %b, %s : i64, i64
      } else {
        %isml = arith.cmpi eq, %kind, %c2 : i64
        %r3:2 = scf.if %isml -> (i64, i64) {
          %gb = llvm.mlir.addressof @ZSTD_ML_BASE : !llvm.ptr
          %gx = llvm.mlir.addressof @ZSTD_ML_BITS : !llvm.ptr
          %b = func.call @ld32s(%gb, %s) : (!llvm.ptr, i64) -> i64
          %x = func.call @ld8(%gx, %s) : (!llvm.ptr, i64) -> i64
          scf.yield %b, %x : i64, i64
        } else {
          scf.yield %s, %c0 : i64, i64
        }
        scf.yield %r3#0, %r3#1 : i64, i64
      }
      scf.yield %r2#0, %r2#1 : i64, i64
    }
    return %r#0, %r#1 : i64, i64
  }

  func.func private @pack(%base: i64, %add: i64, %nb: i64, %st: i64) -> i64 {
    %c32 = arith.constant 32 : i64
    %c40 = arith.constant 40 : i64
    %c48 = arith.constant 48 : i64
    %a = arith.shli %add, %c32 : i64
    %b = arith.shli %nb, %c40 : i64
    %c = arith.shli %st, %c48 : i64
    %r0 = arith.ori %base, %a : i64
    %r1 = arith.ori %r0, %b : i64
    %r = arith.ori %r1, %c : i64
    return %r : i64
  }

  // Builds the decoding table of accuracy lg for norm[0, nsym) (work area)
  // into tab: "less than 1" symbols take the last cells, the others are
  // spread with step 5/8 size + 3 skipping those cells, then each cell gets
  // its state bits and next-state base.  Returns 0, or -4 when the spread
  // does not close.
  func.func private @fse_build(%ws: !llvm.ptr, %tab: !llvm.ptr, %nsym: i64, %lg: i64, %kind: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c63 = arith.constant 63 : i64
    %cm1 = arith.constant -1 : i64
    %cm4 = arith.constant -4 : i64
    %norm = layout.addr %ws, @zstd_dws::@norm : !llvm.ptr
    %next = layout.addr %ws, @zstd_dws::@next : !llvm.ptr
    %sym = layout.addr %ws, @zstd_dws::@spread : !llvm.ptr
    %size = arith.shli %c1, %lg : i64
    %high0 = arith.subi %size, %c1 : i64
    %high = scf.for %s0 = %c0 to %nsym step %c1 iter_args(%h = %high0) -> (i64) : i64 {
      %c = func.call @ld32s(%norm, %s0) : (!llvm.ptr, i64) -> i64
      %lt1 = arith.cmpi eq, %c, %cm1 : i64
      %h1 = scf.if %lt1 -> (i64) {
        func.call @st8(%sym, %h, %s0) : (!llvm.ptr, i64, i64) -> ()
        func.call @st32(%next, %s0, %c1) : (!llvm.ptr, i64, i64) -> ()
        %hd = arith.subi %h, %c1 : i64
        scf.yield %hd : i64
      } else {
        func.call @st32(%next, %s0, %c) : (!llvm.ptr, i64, i64) -> ()
        scf.yield %h : i64
      }
      scf.yield %h1 : i64
    }
    %half = arith.shrui %size, %c1 : i64
    %eighth = arith.shrui %size, %c3 : i64
    %st0 = arith.addi %half, %eighth : i64
    %step = arith.addi %st0, %c3 : i64
    %mask = arith.subi %size, %c1 : i64
    %pos = scf.for %s1 = %c0 to %nsym step %c1 iter_args(%p = %c0) -> (i64) : i64 {
      %c = func.call @ld32s(%norm, %s1) : (!llvm.ptr, i64) -> i64
      %pc = arith.maxsi %c, %c0 : i64
      %pe = scf.for %k = %c0 to %pc step %c1 iter_args(%q = %p) -> (i64) : i64 {
        func.call @st8(%sym, %q, %s1) : (!llvm.ptr, i64, i64) -> ()
        %qs = arith.addi %q, %step : i64
        %q1 = arith.andi %qs, %mask : i64
        %q2 = scf.while (%u = %q1) : (i64) -> i64 {
          %hi = arith.cmpi sgt, %u, %high : i64
          scf.condition(%hi) %u : i64
        } do {
        ^bb0(%u2: i64):
          %us = arith.addi %u2, %step : i64
          %u3 = arith.andi %us, %mask : i64
          scf.yield %u3 : i64
        }
        scf.yield %q2 : i64
      }
      scf.yield %pe : i64
    }
    %closed = arith.cmpi eq, %pos, %c0 : i64
    %r = scf.if %closed -> (i64) {
      scf.for %u = %c0 to %size step %c1 : i64 {
        %sv = func.call @ld8(%sym, %u) : (!llvm.ptr, i64) -> i64
        %ns = func.call @ld32s(%next, %sv) : (!llvm.ptr, i64) -> i64
        %ns1 = arith.addi %ns, %c1 : i64
        func.call @st32(%next, %sv, %ns1) : (!llvm.ptr, i64, i64) -> ()
        %lz = math.ctlz %ns : i64
        %hb = arith.subi %c63, %lz : i64
        %nb = arith.subi %lg, %hb : i64
        %sh = arith.shli %ns, %nb : i64
        %stv = arith.subi %sh, %size : i64
        %info:2 = func.call @sym_info(%kind, %sv) : (i64, i64) -> (i64, i64)
        %e = func.call @pack(%info#0, %info#1, %nb, %stv) : (i64, i64, i64, i64) -> i64
        func.call @st64(%tab, %u, %e) : (!llvm.ptr, i64, i64) -> ()
      }
      scf.yield %c0 : i64
    } else {
      scf.yield %cm4 : i64
    }
    return %r : i64
  }

  // ---- Huffman literals (RFC 8878 4.2) ------------------------------------

  // FSE-compressed Huffman weights in s[p, cend) (4.2.1.2): two states
  // alternate; once a state update overflows the stream, the other state
  // gives the last weight.  Writes the weights to the work area and returns
  // their count (<= 255) or an error.
  func.func private @huf_fse_weights(%ws: !llvm.ptr, %s: !llvm.ptr, %p: i64, %cend: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c6 = arith.constant 6 : i64
    %c11 = arith.constant 11 : i64
    %c40 = arith.constant 40 : i64
    %c48 = arith.constant 48 : i64
    %c64 = arith.constant 64 : i64
    %c253 = arith.constant 253 : i64
    %c255 = arith.constant 255 : i64
    %cm4 = arith.constant -4 : i64
    %cm5 = arith.constant -5 : i64
    %false = arith.constant false
    %true = arith.constant true
    %norm = layout.addr %ws, @zstd_dws::@norm : !llvm.ptr
    %wt = layout.addr %ws, @zstd_dws::@hw_table : !llvm.ptr
    %w = layout.addr %ws, @zstd_dws::@weights : !llvm.ptr
    %sp = llvm.getelementptr %s[%p] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %n = arith.subi %cend, %p : i64
    %nc:3 = func.call @fse_ncount(%sp, %n, %norm, %c11, %c6) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> (i64, i64, i64)
    %bad = arith.cmpi slt, %nc#0, %c0 : i64
    %r = scf.if %bad -> (i64) {
      scf.yield %nc#0 : i64
    } else {
      %b = func.call @fse_build(%ws, %wt, %nc#2, %nc#1, %c3) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
      %bbad = arith.cmpi slt, %b, %c0 : i64
      %r2 = scf.if %bbad -> (i64) {
        scf.yield %b : i64
      } else {
        %bs = llvm.getelementptr %sp[%nc#0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %bn = arith.subi %n, %nc#0 : i64
        %i:3 = func.call @br_init(%bs, %bn) : (!llvm.ptr, i64) -> (i64, i64, i64)
        %ibad = arith.cmpi slt, %i#2, %c0 : i64
        %r3 = scf.if %ibad -> (i64) {
          scf.yield %cm5 : i64
        } else {
          %s1 = func.call @br_bits(%i#1, %i#2, %nc#1) : (i64, i64, i64) -> i64
          %k1 = arith.addi %i#2, %nc#1 : i64
          %s2 = func.call @br_bits(%i#1, %k1, %nc#1) : (i64, i64, i64) -> i64
          %k2 = arith.addi %k1, %nc#1 : i64
          %rl:3 = func.call @br_reload(%bs, %bn, %i#0, %i#1, %k2) : (!llvm.ptr, i64, i64, i64, i64) -> (i64, i64, i64)
          %L:8 = scf.while (%a = %s1, %o = %s2, %cnt = %c0, %pt = %rl#0, %ct = %rl#1, %cs = %rl#2, %done = %false, %err = %c0)
              : (i64, i64, i64, i64, i64, i64, i1, i64) -> (i64, i64, i64, i64, i64, i64, i1, i64) {
            %nd = arith.xori %done, %true : i1
            %ok = arith.cmpi eq, %err, %c0 : i64
            %go = arith.andi %nd, %ok : i1
            scf.condition(%go) %a, %o, %cnt, %pt, %ct, %cs, %done, %err : i64, i64, i64, i64, i64, i64, i1, i64
          } do {
          ^bb0(%ba: i64, %bo: i64, %bcnt: i64, %bpt: i64, %bct: i64, %bcs: i64, %bdone: i1, %berr: i64):
            %full = arith.cmpi sgt, %bcnt, %c253 : i64
            %nx:8 = scf.if %full -> (i64, i64, i64, i64, i64, i64, i1, i64) {
              scf.yield %ba, %bo, %bcnt, %bpt, %bct, %bcs, %bdone, %cm4 : i64, i64, i64, i64, i64, i64, i1, i64
            } else {
              %e = func.call @ld64(%wt, %ba) : (!llvm.ptr, i64) -> i64
              %sy = arith.andi %e, %c255 : i64
              func.call @st8(%w, %bcnt, %sy) : (!llvm.ptr, i64, i64) -> ()
              %e40 = arith.shrui %e, %c40 : i64
              %nbb = arith.andi %e40, %c255 : i64
              %ns = arith.shrui %e, %c48 : i64
              %v = func.call @br_bits(%bct, %bcs, %nbb) : (i64, i64, i64) -> i64
              %a1 = arith.addi %ns, %v : i64
              %cs1 = arith.addi %bcs, %nbb : i64
              %rr:3 = func.call @br_reload(%bs, %bn, %bpt, %bct, %cs1) : (!llvm.ptr, i64, i64, i64, i64) -> (i64, i64, i64)
              %ovf = arith.cmpi sgt, %rr#2, %c64 : i64
              %cnt1 = arith.addi %bcnt, %c1 : i64
              %y:8 = scf.if %ovf -> (i64, i64, i64, i64, i64, i64, i1, i64) {
                %e2 = func.call @ld64(%wt, %bo) : (!llvm.ptr, i64) -> i64
                %sy2 = arith.andi %e2, %c255 : i64
                func.call @st8(%w, %cnt1, %sy2) : (!llvm.ptr, i64, i64) -> ()
                %cnt2 = arith.addi %bcnt, %c2 : i64
                scf.yield %a1, %bo, %cnt2, %rr#0, %rr#1, %rr#2, %true, %c0 : i64, i64, i64, i64, i64, i64, i1, i64
              } else {
                scf.yield %bo, %a1, %cnt1, %rr#0, %rr#1, %rr#2, %false, %c0 : i64, i64, i64, i64, i64, i64, i1, i64
              }
              scf.yield %y#0, %y#1, %y#2, %y#3, %y#4, %y#5, %y#6, %y#7 : i64, i64, i64, i64, i64, i64, i1, i64
            }
            scf.yield %nx#0, %nx#1, %nx#2, %nx#3, %nx#4, %nx#5, %nx#6, %nx#7 : i64, i64, i64, i64, i64, i64, i1, i64
          }
          %failed = arith.cmpi ne, %L#7, %c0 : i64
          %out = arith.select %failed, %L#7, %L#2 : i64
          scf.yield %out : i64
        }
        scf.yield %r3 : i64
      }
      scf.yield %r2 : i64
    }
    return %r : i64
  }

  // Completes the n weights in the work area with the implied last one and
  // builds the 11-bit decoding table: weight w gives a code of mb + 1 - w
  // bits; codes are assigned from the lowest weight up, by symbol within a
  // weight.  Returns 0, or -4 when the weights do not form a prefix code of
  // at most 11 bits with an even number (>= 2) of longest codes.
  func.func private @huf_build(%ws: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %c11 = arith.constant 11 : i64
    %c64 = arith.constant 64 : i64
    %cm4 = arith.constant -4 : i64
    %false = arith.constant false
    %w = layout.addr %ws, @zstd_dws::@weights : !llvm.ptr
    %acc:3 = scf.for %i = %c0 to %n step %c1 iter_args(%tot = %c0, %bad = %false, %ones = %c0) -> (i64, i1, i64) : i64 {
      %wi = func.call @ld8(%w, %i) : (!llvm.ptr, i64) -> i64
      %big = arith.cmpi ugt, %wi, %c11 : i64
      %bad1 = arith.ori %bad, %big : i1
      %nz = arith.cmpi ne, %wi, %c0 : i64
      %wm = arith.subi %wi, %c1 : i64
      %wc = arith.select %nz, %wm, %c0 : i64
      %pw = arith.shli %c1, %wc : i64
      %add = arith.select %nz, %pw, %c0 : i64
      %tot1 = arith.addi %tot, %add : i64
      %one = arith.cmpi eq, %wi, %c1 : i64
      %oi = arith.extui %one : i1 to i64
      %ones1 = arith.addi %ones, %oi : i64
      scf.yield %tot1, %bad1, %ones1 : i64, i1, i64
    }
    %empty = arith.cmpi eq, %acc#0, %c0 : i64
    %bad0 = arith.ori %acc#1, %empty : i1
    %r = scf.if %bad0 -> (i64) {
      scf.yield %cm4 : i64
    } else {
      %lz = math.ctlz %acc#0 : i64
      %mb = arith.subi %c64, %lz : i64
      %pm = arith.shli %c1, %mb : i64
      %rest = arith.subi %pm, %acc#0 : i64
      %rm = arith.subi %rest, %c1 : i64
      %ra = arith.andi %rest, %rm : i64
      %notpow = arith.cmpi ne, %ra, %c0 : i64
      %lzr = math.ctlz %rest : i64
      %lw = arith.subi %c64, %lzr : i64
      %lone = arith.cmpi eq, %lw, %c1 : i64
      %li = arith.extui %lone : i1 to i64
      %ones = arith.addi %acc#2, %li : i64
      %few = arith.cmpi ult, %ones, %c2 : i64
      %deep = arith.cmpi ugt, %mb, %c11 : i64
      %b1 = arith.ori %notpow, %few : i1
      %b2 = arith.ori %b1, %deep : i1
      %r2 = scf.if %b2 -> (i64) {
        scf.yield %cm4 : i64
      } else {
        func.call @st8(%w, %n, %lw) : (!llvm.ptr, i64, i64) -> ()
        %nsym = arith.addi %n, %c1 : i64
        %mb1 = arith.addi %mb, %c1 : i64
        %spare = arith.subi %c11, %mb : i64
        %end = scf.for %wt = %c1 to %mb1 step %c1 iter_args(%pos = %c0) -> (i64) : i64 {
          %wm1 = arith.subi %wt, %c1 : i64
          %lg = arith.addi %wm1, %spare : i64
          %cells = arith.shli %c1, %lg : i64
          %len = arith.subi %mb1, %wt : i64
          %lsh = arith.shli %len, %c8 : i64
          %pe = scf.for %sy = %c0 to %nsym step %c1 iter_args(%q = %pos) -> (i64) : i64 {
            %ws1 = func.call @ld8(%w, %sy) : (!llvm.ptr, i64) -> i64
            %hit = arith.cmpi eq, %ws1, %wt : i64
            %q2 = scf.if %hit -> (i64) {
              %ent = arith.ori %sy, %lsh : i64
              %qe = arith.addi %q, %cells : i64
              scf.for %k = %q to %qe step %c1 : i64 {
                %ent16 = arith.trunci %ent : i64 to i16
                layout.store %ent16, %ws, @zstd_dws::@huf[%k] : i16, !llvm.ptr
              }
              scf.yield %qe : i64
            } else {
              scf.yield %q : i64
            }
            scf.yield %q2 : i64
          }
          scf.yield %pe : i64
        }
        scf.yield %c0 : i64
      }
      scf.yield %r2 : i64
    }
    return %r : i64
  }

  // Huffman tree description (4.2.1) at s[ip, end): header byte >= 128 means
  // hb - 127 direct 4-bit weights, else hb bytes of FSE-compressed weights.
  // Builds the table at the work area start; returns the new ip or an error.
  func.func private @huf_desc(%ws: !llvm.ptr, %s: !llvm.ptr, %ip: i64, %end: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c15 = arith.constant 15 : i64
    %c127 = arith.constant 127 : i64
    %c128 = arith.constant 128 : i64
    %cm2 = arith.constant -2 : i64
    %cm4 = arith.constant -4 : i64
    %w = layout.addr %ws, @zstd_dws::@weights : !llvm.ptr
    %none = arith.cmpi sge, %ip, %end : i64
    %r = scf.if %none -> (i64) {
      scf.yield %cm2 : i64
    } else {
      %hb = func.call @ld8(%s, %ip) : (!llvm.ptr, i64) -> i64
      %p = arith.addi %ip, %c1 : i64
      %avail = arith.subi %end, %p : i64
      %direct = arith.cmpi uge, %hb, %c128 : i64
      %r2 = scf.if %direct -> (i64) {
        %n = arith.subi %hb, %c127 : i64
        %n1 = arith.addi %n, %c1 : i64
        %nb = arith.shrui %n1, %c1 : i64
        %short = arith.cmpi sgt, %nb, %avail : i64
        %r3 = scf.if %short -> (i64) {
          scf.yield %cm2 : i64
        } else {
          scf.for %i = %c0 to %n step %c1 : i64 {
            %bi = arith.shrui %i, %c1 : i64
            %at = arith.addi %p, %bi : i64
            %byte = func.call @ld8(%s, %at) : (!llvm.ptr, i64) -> i64
            %odd = arith.andi %i, %c1 : i64
            %isodd = arith.cmpi ne, %odd, %c0 : i64
            %hi = arith.shrui %byte, %c4 : i64
            %lo = arith.andi %byte, %c15 : i64
            %v = arith.select %isodd, %lo, %hi : i64
            func.call @st8(%w, %i, %v) : (!llvm.ptr, i64, i64) -> ()
          }
          %b = func.call @huf_build(%ws, %n) : (!llvm.ptr, i64) -> i64
          %next = arith.addi %p, %nb : i64
          %failed = arith.cmpi slt, %b, %c0 : i64
          %o = arith.select %failed, %b, %next : i64
          scf.yield %o : i64
        }
        scf.yield %r3 : i64
      } else {
        %zero = arith.cmpi eq, %hb, %c0 : i64
        %short = arith.cmpi sgt, %hb, %avail : i64
        %r3 = scf.if %zero -> (i64) {
          scf.yield %cm4 : i64
        } else {
          %r4 = scf.if %short -> (i64) {
            scf.yield %cm2 : i64
          } else {
            %cend = arith.addi %p, %hb : i64
            %cnt = func.call @huf_fse_weights(%ws, %s, %p, %cend) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
            %cbad = arith.cmpi slt, %cnt, %c0 : i64
            %r5 = scf.if %cbad -> (i64) {
              scf.yield %cnt : i64
            } else {
              %b = func.call @huf_build(%ws, %cnt) : (!llvm.ptr, i64) -> i64
              %failed = arith.cmpi slt, %b, %c0 : i64
              %o = arith.select %failed, %b, %cend : i64
              scf.yield %o : i64
            }
            scf.yield %r5 : i64
          }
          scf.yield %r4 : i64
        }
        scf.yield %r3 : i64
      }
      scf.yield %r2 : i64
    }
    return %r : i64
  }

  // One literal from the next 11 bits; returns the new consumed count.
  func.func private @huf_sym(%tab: !llvm.ptr, %cont: i64, %cons: i64, %out: !llvm.ptr, %i: i64) -> i64 {
    %c8 = arith.constant 8 : i64
    %c53 = arith.constant 53 : i64
    %c63 = arith.constant 63 : i64
    %c255 = arith.constant 255 : i64
    %sh = arith.andi %cons, %c63 : i64
    %a = arith.shli %cont, %sh : i64
    %idx = arith.shrui %a, %c53 : i64
    %e = func.call @ld16(%tab, %idx) : (!llvm.ptr, i64) -> i64
    %sy = arith.andi %e, %c255 : i64
    func.call @st8(%out, %i, %sy) : (!llvm.ptr, i64, i64) -> ()
    %nb = arith.shrui %e, %c8 : i64
    %r = arith.addi %cons, %nb : i64
    return %r : i64
  }

  // Four literals out[k .. k+3] of the stream s[0, size) from state (ptr,
  // cont, cons): one reload (at most 7 bits stay consumed in the container
  // unless the stream start is reached) then four 11-bit lookups, 44 bits
  // at most.  Returns the new state.
  func.func private @huf_quad(%tab: !llvm.ptr, %s: !llvm.ptr, %size: i64, %out: !llvm.ptr, %k: i64,
                              %pt: i64, %ct: i64, %cs: i64) -> (i64, i64, i64) {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %rl:3 = func.call @br_reload(%s, %size, %pt, %ct, %cs) : (!llvm.ptr, i64, i64, i64, i64) -> (i64, i64, i64)
    %k1 = arith.addi %k, %c1 : i64
    %k2 = arith.addi %k, %c2 : i64
    %k3 = arith.addi %k, %c3 : i64
    %q0 = func.call @huf_sym(%tab, %rl#1, %rl#2, %out, %k) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %q1 = func.call @huf_sym(%tab, %rl#1, %q0, %out, %k1) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %q2 = func.call @huf_sym(%tab, %rl#1, %q1, %out, %k2) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %q3 = func.call @huf_sym(%tab, %rl#1, %q2, %out, %k3) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    return %rl#0, %rl#1, %q3 : i64, i64, i64
  }

  // Literals k0 .. n-1 of the Huffman stream s[0, size) into out from state
  // (ptr, cont, cons), four per reload while four remain.  Returns 0, or -5
  // unless the stream is then consumed exactly.
  func.func private @huf_rest(%tab: !llvm.ptr, %s: !llvm.ptr, %size: i64, %out: !llvm.ptr, %k0: i64, %n: i64,
                              %pt0: i64, %ct0: i64, %cs0: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %cm5 = arith.constant -5 : i64
    %L:4 = scf.while (%k = %k0, %pt = %pt0, %ct = %ct0, %cs = %cs0) : (i64, i64, i64, i64) -> (i64, i64, i64, i64) {
      %more = arith.cmpi slt, %k, %n : i64
      scf.condition(%more) %k, %pt, %ct, %cs : i64, i64, i64, i64
    } do {
    ^bb0(%bk: i64, %bpt: i64, %bct: i64, %bcs: i64):
      %left = arith.subi %n, %bk : i64
      %four = arith.cmpi sge, %left, %c4 : i64
      %nx:4 = scf.if %four -> (i64, i64, i64, i64) {
        %q:3 = func.call @huf_quad(%tab, %s, %size, %out, %bk, %bpt, %bct, %bcs) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64) -> (i64, i64, i64)
        %k4 = arith.addi %bk, %c4 : i64
        scf.yield %k4, %q#0, %q#1, %q#2 : i64, i64, i64, i64
      } else {
        %rl:3 = func.call @br_reload(%s, %size, %bpt, %bct, %bcs) : (!llvm.ptr, i64, i64, i64, i64) -> (i64, i64, i64)
        %q0 = func.call @huf_sym(%tab, %rl#1, %rl#2, %out, %bk) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
        %k1 = arith.addi %bk, %c1 : i64
        scf.yield %k1, %rl#0, %rl#1, %q0 : i64, i64, i64, i64
      }
      scf.yield %nx#0, %nx#1, %nx#2, %nx#3 : i64, i64, i64, i64
    }
    %fl:3 = func.call @br_reload(%s, %size, %L#1, %L#2, %L#3) : (!llvm.ptr, i64, i64, i64, i64) -> (i64, i64, i64)
    %done = func.call @br_done(%fl#0, %fl#2) : (i64, i64) -> i1
    %o = arith.select %done, %c0, %cm5 : i64
    return %o : i64
  }

  // Decodes n literals from the Huffman stream s[0, size) into out.
  // Returns 0, or -5 unless the stream is consumed exactly.
  func.func private @huf_stream(%tab: !llvm.ptr, %s: !llvm.ptr, %size: i64, %out: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %cm5 = arith.constant -5 : i64
    %i:3 = func.call @br_init(%s, %size) : (!llvm.ptr, i64) -> (i64, i64, i64)
    %bad = arith.cmpi slt, %i#2, %c0 : i64
    %r = scf.if %bad -> (i64) {
      scf.yield %cm5 : i64
    } else {
      %e = func.call @huf_rest(%tab, %s, %size, %out, %c0, %n, %i#0, %i#1, %i#2) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
      scf.yield %e : i64
    }
    return %r : i64
  }

  // Four Huffman streams after the 6-byte jump table at s[q, cend); streams
  // 1-3 decode (rs + 3) / 4 literals each, stream 4 the rest.  The four are
  // decoded in lockstep, four literals from each per step, while every
  // stream has four left (HUF_decompress4X1_usingDTable_internal_body: four
  // independent dependency chains instead of one), then each finishes alone.
  func.func private @huf_four(%tab: !llvm.ptr, %s: !llvm.ptr, %q: i64, %cend: i64, %out: !llvm.ptr, %rs: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %cm5 = arith.constant -5 : i64
    %avail = arith.subi %cend, %q : i64
    %short = arith.cmpi slt, %avail, %c6 : i64
    %r = scf.if %short -> (i64) {
      scf.yield %cm5 : i64
    } else {
      %q2 = arith.addi %q, %c2 : i64
      %q4 = arith.addi %q, %c4 : i64
      %z1 = func.call @le(%s, %q, %c2) : (!llvm.ptr, i64, i64) -> i64
      %z2 = func.call @le(%s, %q2, %c2) : (!llvm.ptr, i64, i64) -> i64
      %z3 = func.call @le(%s, %q4, %c2) : (!llvm.ptr, i64, i64) -> i64
      %b1 = arith.addi %q, %c6 : i64
      %t0 = arith.subi %cend, %b1 : i64
      %t1 = arith.subi %t0, %z1 : i64
      %t2 = arith.subi %t1, %z2 : i64
      %z4 = arith.subi %t2, %z3 : i64
      %rs3 = arith.addi %rs, %c3 : i64
      %seg = arith.divui %rs3, %c4 : i64
      %seg3 = arith.muli %seg, %c3 : i64
      %last = arith.subi %rs, %seg3 : i64
      %neg4 = arith.cmpi slt, %z4, %c0 : i64
      %negl = arith.cmpi slt, %last, %c0 : i64
      %inval = arith.ori %neg4, %negl : i1
      %r2 = scf.if %inval -> (i64) {
        scf.yield %cm5 : i64
      } else {
        %b2 = arith.addi %b1, %z1 : i64
        %b3 = arith.addi %b2, %z2 : i64
        %b4 = arith.addi %b3, %z3 : i64
        %o2 = llvm.getelementptr %out[%seg] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %seg2 = arith.addi %seg, %seg : i64
        %o3 = llvm.getelementptr %out[%seg2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %o4 = llvm.getelementptr %out[%seg3] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %s1 = llvm.getelementptr %s[%b1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %s2 = llvm.getelementptr %s[%b2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %s3 = llvm.getelementptr %s[%b3] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %s4 = llvm.getelementptr %s[%b4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %i1:3 = func.call @br_init(%s1, %z1) : (!llvm.ptr, i64) -> (i64, i64, i64)
        %i2:3 = func.call @br_init(%s2, %z2) : (!llvm.ptr, i64) -> (i64, i64, i64)
        %i3:3 = func.call @br_init(%s3, %z3) : (!llvm.ptr, i64) -> (i64, i64, i64)
        %i4:3 = func.call @br_init(%s4, %z4) : (!llvm.ptr, i64) -> (i64, i64, i64)
        %e1 = arith.cmpi slt, %i1#2, %c0 : i64
        %e2 = arith.cmpi slt, %i2#2, %c0 : i64
        %e3 = arith.cmpi slt, %i3#2, %c0 : i64
        %e4 = arith.cmpi slt, %i4#2, %c0 : i64
        %e12 = arith.ori %e1, %e2 : i1
        %e34 = arith.ori %e3, %e4 : i1
        %ebad = arith.ori %e12, %e34 : i1
        %r3 = scf.if %ebad -> (i64) {
          scf.yield %cm5 : i64
        } else {
          // Lockstep while all four have four literals left (the last
          // stream has the fewest).
          %nq = arith.divui %last, %c4 : i64
          %kq = arith.muli %nq, %c4 : i64
          %L:12 = scf.for %k = %c0 to %kq step %c4
              iter_args(%p1 = %i1#0, %t1a = %i1#1, %u1 = %i1#2, %p2 = %i2#0, %t2a = %i2#1, %u2 = %i2#2,
                        %p3 = %i3#0, %t3a = %i3#1, %u3 = %i3#2, %p4 = %i4#0, %t4a = %i4#1, %u4 = %i4#2)
              -> (i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64) : i64 {
            %a:3 = func.call @huf_quad(%tab, %s1, %z1, %out, %k, %p1, %t1a, %u1) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64) -> (i64, i64, i64)
            %b:3 = func.call @huf_quad(%tab, %s2, %z2, %o2, %k, %p2, %t2a, %u2) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64) -> (i64, i64, i64)
            %c:3 = func.call @huf_quad(%tab, %s3, %z3, %o3, %k, %p3, %t3a, %u3) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64) -> (i64, i64, i64)
            %d:3 = func.call @huf_quad(%tab, %s4, %z4, %o4, %k, %p4, %t4a, %u4) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64) -> (i64, i64, i64)
            scf.yield %a#0, %a#1, %a#2, %b#0, %b#1, %b#2, %c#0, %c#1, %c#2, %d#0, %d#1, %d#2
                : i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64
          }
          %f1 = func.call @huf_rest(%tab, %s1, %z1, %out, %kq, %seg, %L#0, %L#1, %L#2) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
          %f2 = func.call @huf_rest(%tab, %s2, %z2, %o2, %kq, %seg, %L#3, %L#4, %L#5) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
          %f3 = func.call @huf_rest(%tab, %s3, %z3, %o3, %kq, %seg, %L#6, %L#7, %L#8) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
          %f4 = func.call @huf_rest(%tab, %s4, %z4, %o4, %kq, %last, %L#9, %L#10, %L#11) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
          %a1 = arith.ori %f1, %f2 : i64
          %a2 = arith.ori %a1, %f3 : i64
          %a3 = arith.ori %a2, %f4 : i64
          %anybad = arith.cmpi ne, %a3, %c0 : i64
          %o = arith.select %anybad, %cm5, %c0 : i64
          scf.yield %o : i64
        }
        scf.yield %r3 : i64
      }
      scf.yield %r2 : i64
    }
    return %r : i64
  }

  // Literals_Section (3.1.1.3.1) at s[ip, end): the literals go to the
  // literal buffer.  Returns (count, new ip); a negative new ip is an error.
  func.func private @literals(%ws: !llvm.ptr, %s: !llvm.ptr, %ip: i64, %end: i64, %bmax: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c10 = arith.constant 10 : i64
    %c14 = arith.constant 14 : i64
    %c18 = arith.constant 18 : i64
    %cm2 = arith.constant -2 : i64
    %cm3 = arith.constant -3 : i64
    %cm4 = arith.constant -4 : i64
    %lit = layout.addr %ws, @zstd_dws::@lit : !llvm.ptr
    %none = arith.cmpi sge, %ip, %end : i64
    %r:2 = scf.if %none -> (i64, i64) {
      scf.yield %c0, %cm2 : i64, i64
    } else {
      %b0 = func.call @ld8(%s, %ip) : (!llvm.ptr, i64) -> i64
      %lt = arith.andi %b0, %c3 : i64
      %b0s = arith.shrui %b0, %c2 : i64
      %sf = arith.andi %b0s, %c3 : i64
      %avail = arith.subi %end, %ip : i64
      %plain = arith.cmpi ult, %lt, %c2 : i64
      %r2:2 = scf.if %plain -> (i64, i64) {
        // Raw / RLE: 5-, 12- or 20-bit Regenerated_Size.
        %sf0 = arith.andi %sf, %c1 : i64
        %one = arith.cmpi eq, %sf0, %c0 : i64
        %two = arith.cmpi eq, %sf, %c1 : i64
        %h23 = arith.select %two, %c2, %c3 : i64
        %h = arith.select %one, %c1, %h23 : i64
        %sh = arith.select %one, %c3, %c4 : i64
        %short = arith.cmpi sgt, %h, %avail : i64
        %r3:2 = scf.if %short -> (i64, i64) {
          scf.yield %c0, %cm2 : i64, i64
        } else {
          %hv = func.call @le(%s, %ip, %h) : (!llvm.ptr, i64, i64) -> i64
          %rs = arith.shrui %hv, %sh : i64
          %p = arith.addi %ip, %h : i64
          %left = arith.subi %end, %p : i64
          %toobig = arith.cmpi ugt, %rs, %bmax : i64
          %raw = arith.cmpi eq, %lt, %c0 : i64
          %need = arith.select %raw, %rs, %c1 : i64
          %trunc = arith.cmpi sgt, %need, %left : i64
          %r4:2 = scf.if %toobig -> (i64, i64) {
            scf.yield %c0, %cm3 : i64, i64
          } else {
            %r5:2 = scf.if %trunc -> (i64, i64) {
              scf.yield %c0, %cm2 : i64, i64
            } else {
              scf.if %raw {
                %sp = llvm.getelementptr %s[%p] : (!llvm.ptr, i64) -> !llvm.ptr, i8
                %u = llvm.call @memcpy(%lit, %sp, %rs) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
              } else {
                %bv = func.call @ld8(%s, %p) : (!llvm.ptr, i64) -> i64
                %b8 = arith.trunci %bv : i64 to i8
                %u = llvm.call @memset(%lit, %b8, %rs) : (!llvm.ptr, i8, i64) -> !llvm.ptr
              }
              %np = arith.addi %p, %need : i64
              scf.yield %rs, %np : i64, i64
            }
            scf.yield %r5#0, %r5#1 : i64, i64
          }
          scf.yield %r4#0, %r4#1 : i64, i64
        }
        scf.yield %r3#0, %r3#1 : i64, i64
      } else {
        // Compressed / Treeless: 1 stream (sf 0) or 4, sizes of 10, 10, 14
        // or 18 bits.
        %f0 = arith.cmpi ule, %sf, %c1 : i64
        %f2 = arith.cmpi eq, %sf, %c2 : i64
        %h45 = arith.select %f2, %c4, %c5 : i64
        %h = arith.select %f0, %c3, %h45 : i64
        %nb1418 = arith.select %f2, %c14, %c18 : i64
        %nbits = arith.select %f0, %c10, %nb1418 : i64
        %four = arith.cmpi ne, %sf, %c0 : i64
        %short = arith.cmpi sgt, %h, %avail : i64
        %r3:2 = scf.if %short -> (i64, i64) {
          scf.yield %c0, %cm2 : i64, i64
        } else {
          %hv = func.call @le(%s, %ip, %h) : (!llvm.ptr, i64, i64) -> i64
          %v = arith.shrui %hv, %c4 : i64
          %pm = arith.shli %c1, %nbits : i64
          %m = arith.subi %pm, %c1 : i64
          %rs = arith.andi %v, %m : i64
          %vs = arith.shrui %v, %nbits : i64
          %cs = arith.andi %vs, %m : i64
          %p = arith.addi %ip, %h : i64
          %left = arith.subi %end, %p : i64
          %toobig = arith.cmpi ugt, %rs, %bmax : i64
          %trunc = arith.cmpi sgt, %cs, %left : i64
          %r4:2 = scf.if %toobig -> (i64, i64) {
            scf.yield %c0, %cm3 : i64, i64
          } else {
            %r5:2 = scf.if %trunc -> (i64, i64) {
              scf.yield %c0, %cm2 : i64, i64
            } else {
              %cend = arith.addi %p, %cs : i64
              %fresh = arith.cmpi eq, %lt, %c2 : i64
              %q = scf.if %fresh -> (i64) {
                %d = func.call @huf_desc(%ws, %s, %p, %cend) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
                %dok = arith.cmpi sge, %d, %c0 : i64
                scf.if %dok {
                  layout.store %c1, %ws, @zstd_dws::@huf_valid : i64, !llvm.ptr
                }
                scf.yield %d : i64
              } else {
                %valid = layout.load %ws, @zstd_dws::@huf_valid : !llvm.ptr -> i64
                %have = arith.cmpi ne, %valid, %c0 : i64
                %qq = arith.select %have, %p, %cm4 : i64
                scf.yield %qq : i64
              }
              %qbad = arith.cmpi slt, %q, %c0 : i64
              %r6:2 = scf.if %qbad -> (i64, i64) {
                scf.yield %c0, %q : i64, i64
              } else {
                %e = scf.if %four -> (i64) {
                  %htab = layout.addr %ws, @zstd_dws::@huf : !llvm.ptr
                  %e4 = func.call @huf_four(%htab, %s, %q, %cend, %lit, %rs) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
                  scf.yield %e4 : i64
                } else {
                  %sq = llvm.getelementptr %s[%q] : (!llvm.ptr, i64) -> !llvm.ptr, i8
                  %sz = arith.subi %cend, %q : i64
                  %htab = layout.addr %ws, @zstd_dws::@huf : !llvm.ptr
                  %e1 = func.call @huf_stream(%htab, %sq, %sz, %lit, %rs) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
                  scf.yield %e1 : i64
                }
                %ebad = arith.cmpi slt, %e, %c0 : i64
                %np = arith.select %ebad, %e, %cend : i64
                scf.yield %rs, %np : i64, i64
              }
              scf.yield %r6#0, %r6#1 : i64, i64
            }
            scf.yield %r5#0, %r5#1 : i64, i64
          }
          scf.yield %r4#0, %r4#1 : i64, i64
        }
        scf.yield %r3#0, %r3#1 : i64, i64
      }
      scf.yield %r2#0, %r2#1 : i64, i64
    }
    return %r#0, %r#1 : i64, i64
  }

  // ---- sequences (RFC 8878 3.1.1.3.2) ------------------------------------

  // Sets up the decoding table of kind (0 LL, 1 OF, 2 ML) for mode (0
  // Predefined, 1 RLE, 2 FSE_Compressed, 3 Repeat) from s[ip, end) and
  // records it and its accuracy in the frame context: Predefined points at
  // the generated table, RLE and FSE_Compressed build into the work area,
  // Repeat keeps the previous one.  Returns the new ip or an error.
  func.func private @seq_table(%ws: !llvm.ptr, %s: !llvm.ptr, %ip: i64, %end: i64, %mode: i64, %kind: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c31 = arith.constant 31 : i64
    %c35 = arith.constant 35 : i64
    %c52 = arith.constant 52 : i64
    %cm2 = arith.constant -2 : i64
    %cm4 = arith.constant -4 : i64
    %llt = layout.addr %ws, @zstd_dws::@ll_table : !llvm.ptr
    %oft = layout.addr %ws, @zstd_dws::@of_table : !llvm.ptr
    %mlt = layout.addr %ws, @zstd_dws::@ml_table : !llvm.ptr
    %isll = arith.cmpi eq, %kind, %c0 : i64
    %isof = arith.cmpi eq, %kind, %c1 : i64
    %t1 = arith.select %isof, %oft, %mlt : !llvm.ptr
    %tab = arith.select %isll, %llt, %t1 : !llvm.ptr
    %m1 = arith.select %isof, %c31, %c52 : i64
    %maxsym = arith.select %isll, %c35, %m1 : i64
    %l1 = arith.select %isof, %c8, %c9 : i64
    %maxlog = arith.select %isll, %c9, %l1 : i64
    %dlog = arith.select %isof, %c5, %c6 : i64
    %pll = llvm.mlir.addressof @ZSTD_PREDEF_LL : !llvm.ptr
    %pof = llvm.mlir.addressof @ZSTD_PREDEF_OF : !llvm.ptr
    %pml = llvm.mlir.addressof @ZSTD_PREDEF_ML : !llvm.ptr
    %p1 = arith.select %isof, %pof, %pml : !llvm.ptr
    %pdef = arith.select %isll, %pll, %p1 : !llvm.ptr
    %norm = layout.addr %ws, @zstd_dws::@norm : !llvm.ptr
    %pre = arith.cmpi eq, %mode, %c0 : i64
    %rle = arith.cmpi eq, %mode, %c1 : i64
    %fse = arith.cmpi eq, %mode, %c2 : i64
    %r = scf.if %pre -> (i64) {
      layout.store %pdef, %ws, @zstd_dws::@tables[%kind] : !llvm.ptr, !llvm.ptr
      layout.store %dlog, %ws, @zstd_dws::@table_log[%kind] : i64, !llvm.ptr
      scf.yield %ip : i64
    } else {
      %r2 = scf.if %rle -> (i64) {
        %none = arith.cmpi sge, %ip, %end : i64
        %r3 = scf.if %none -> (i64) {
          scf.yield %cm2 : i64
        } else {
          %sy = func.call @ld8(%s, %ip) : (!llvm.ptr, i64) -> i64
          %big = arith.cmpi ugt, %sy, %maxsym : i64
          %r4 = scf.if %big -> (i64) {
            scf.yield %cm4 : i64
          } else {
            %info:2 = func.call @sym_info(%kind, %sy) : (i64, i64) -> (i64, i64)
            %e = func.call @pack(%info#0, %info#1, %c0, %c0) : (i64, i64, i64, i64) -> i64
            func.call @st64(%tab, %c0, %e) : (!llvm.ptr, i64, i64) -> ()
            layout.store %tab, %ws, @zstd_dws::@tables[%kind] : !llvm.ptr, !llvm.ptr
            layout.store %c0, %ws, @zstd_dws::@table_log[%kind] : i64, !llvm.ptr
            %np = arith.addi %ip, %c1 : i64
            scf.yield %np : i64
          }
          scf.yield %r4 : i64
        }
        scf.yield %r3 : i64
      } else {
        %r3 = scf.if %fse -> (i64) {
          %sp = llvm.getelementptr %s[%ip] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %avail = arith.subi %end, %ip : i64
          %nc:3 = func.call @fse_ncount(%sp, %avail, %norm, %maxsym, %maxlog) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> (i64, i64, i64)
          %nbad = arith.cmpi slt, %nc#0, %c0 : i64
          %r4 = scf.if %nbad -> (i64) {
            scf.yield %nc#0 : i64
          } else {
            %b = func.call @fse_build(%ws, %tab, %nc#2, %nc#1, %kind) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
            layout.store %tab, %ws, @zstd_dws::@tables[%kind] : !llvm.ptr, !llvm.ptr
            layout.store %nc#1, %ws, @zstd_dws::@table_log[%kind] : i64, !llvm.ptr
            %bad = arith.cmpi slt, %b, %c0 : i64
            %np = arith.addi %ip, %nc#0 : i64
            %o = arith.select %bad, %b, %np : i64
            scf.yield %o : i64
          }
          scf.yield %r4 : i64
        } else {
          %lg = layout.load %ws, @zstd_dws::@table_log[%kind] : !llvm.ptr -> i64
          %none = arith.cmpi slt, %lg, %c0 : i64
          %o = arith.select %none, %cm4, %ip : i64
          scf.yield %o : i64
        }
        scf.yield %r3 : i64
      }
      scf.yield %r2 : i64
    }
    return %r : i64
  }

  // Repeat offsets (3.1.1.5): returns (offset, rep1', rep2', rep3').
  func.func private @rep(%ov: i64, %ll: i64, %r1: i64, %r2: i64, %r3: i64) -> (i64, i64, i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %fresh = arith.cmpi ugt, %ov, %c3 : i64
    %o = arith.subi %ov, %c3 : i64
    %ll0 = arith.cmpi eq, %ll, %c0 : i64
    %shift = arith.extui %ll0 : i1 to i64
    %ovm = arith.subi %ov, %c1 : i64
    %idx = arith.addi %ovm, %shift : i64
    %i0 = arith.cmpi eq, %idx, %c0 : i64
    %i1 = arith.cmpi eq, %idx, %c1 : i64
    %i2 = arith.cmpi eq, %idx, %c2 : i64
    %r1m = arith.subi %r1, %c1 : i64
    // idx 0: rep1 unchanged; 1: rep2 to front; 2: rep3 to front; 3: rep1 - 1.
    %a12 = arith.select %i2, %r3, %r1m : i64
    %a1 = arith.select %i1, %r2, %a12 : i64
    %ar = arith.select %i0, %r1, %a1 : i64
    %b2 = arith.select %i0, %r2, %r1 : i64
    %b3a = arith.select %i1, %r3, %r2 : i64
    %b3 = arith.select %i0, %r3, %b3a : i64
    %off = arith.select %fresh, %o, %ar : i64
    %n2 = arith.select %fresh, %r1, %b2 : i64
    %n3 = arith.select %fresh, %r2, %b3 : i64
    return %off, %off, %n2, %n3 : i64, i64, i64, i64
  }

  // Appends n bytes from src at dst[op]; -3 past the block limit, -1 past cap.
  func.func private @put(%dst: !llvm.ptr, %cap: i64, %lim: i64, %op: i64, %src: !llvm.ptr, %n: i64) -> i64 {
    %cm1 = arith.constant -1 : i64
    %cm3 = arith.constant -3 : i64
    %e = arith.addi %op, %n : i64
    %blk = arith.cmpi sgt, %e, %lim : i64
    %full = arith.cmpi sgt, %e, %cap : i64
    %r = scf.if %blk -> (i64) {
      scf.yield %cm3 : i64
    } else {
      %r2 = scf.if %full -> (i64) {
        scf.yield %cm1 : i64
      } else {
        %dp = llvm.getelementptr %dst[%op] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %u = llvm.call @memcpy(%dp, %src, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        scf.yield %e : i64
      }
      scf.yield %r2 : i64
    }
    return %r : i64
  }

  // Match of ml bytes at distance off ending the output at mpos + ml.
  // With 16 bytes of slack before cap: off >= 16 copies 16 bytes per step;
  // a shorter distance first spreads the pattern over 8 bytes so the source
  // then trails by at least 8 (ZSTD_overlapCopy8: bytes 0-3 one by one,
  // bytes 4-7 from the source advanced by {0,1,2,1,4,4,4,4}[off], the source
  // then moved back by {8,8,8,7,8,9,10,11}[off] - 8) and copies 8 bytes per
  // step (zstd_decompress_block.c ZSTD_execSequence).  Without the slack:
  // memcpy when the source does not overlap, else bytewise.
  func.func private @copy_match(%dst: !llvm.ptr, %cap: i64, %mpos: i64, %off: i64, %ml: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %from = arith.subi %mpos, %off : i64
    %e = arith.addi %mpos, %ml : i64
    %e16 = arith.addi %e, %c16 : i64
    %slack = arith.cmpi sle, %e16, %cap : i64
    %dp = llvm.getelementptr %dst[%mpos] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %sp = llvm.getelementptr %dst[%from] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    scf.if %slack {
      %far = arith.cmpi sge, %off, %c16 : i64
      scf.if %far {
        func.call @wild(%dp, %sp, %ml) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      } else {
        %near = arith.cmpi slt, %off, %c8 : i64
        %s8 = scf.if %near -> (i64) {
          scf.for %k = %c0 to %c4 step %c1 : i64 {
            %b = func.call @ld8(%sp, %k) : (!llvm.ptr, i64) -> i64
            func.call @st8(%dp, %k, %b) : (!llvm.ptr, i64, i64) -> ()
          }
          %ti = llvm.mlir.addressof @OVL_INC : !llvm.ptr
          %td = llvm.mlir.addressof @OVL_DEC : !llvm.ptr
          %inc = func.call @ld8(%ti, %off) : (!llvm.ptr, i64) -> i64
          %dec = func.call @ld8(%td, %off) : (!llvm.ptr, i64) -> i64
          %s1 = arith.addi %from, %inc : i64
          %sq = llvm.getelementptr %dst[%s1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %v = llvm.load %sq {alignment = 1 : i64} : !llvm.ptr -> i32
          %d4 = llvm.getelementptr %dp[4] : (!llvm.ptr) -> !llvm.ptr, i8
          llvm.store %v, %d4 {alignment = 1 : i64} : i32, !llvm.ptr
          %s2 = arith.subi %s1, %dec : i64
          %s3 = arith.addi %s2, %c8 : i64
          scf.yield %s3 : i64
        } else {
          %w = func.call @ldu64(%sp, %c0) : (!llvm.ptr, i64) -> i64
          func.call @stu64(%dp, %c0, %w) : (!llvm.ptr, i64, i64) -> ()
          %s3 = arith.addi %from, %c8 : i64
          scf.yield %s3 : i64
        }
        // The rest trails the output by at least 8 bytes.
        %m8 = arith.addi %mpos, %c8 : i64
        scf.for %k = %c8 to %ml step %c8 : i64 {
          %k8 = arith.subi %k, %c8 : i64
          %sk = arith.addi %s8, %k8 : i64
          %dk = arith.addi %m8, %k8 : i64
          %w = func.call @ldu64(%dst, %sk) : (!llvm.ptr, i64) -> i64
          func.call @stu64(%dst, %dk, %w) : (!llvm.ptr, i64, i64) -> ()
        }
      }
    } else {
      %apart = arith.cmpi sge, %off, %ml : i64
      scf.if %apart {
        %u = llvm.call @memcpy(%dp, %sp, %ml) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      } else {
        scf.for %k = %c0 to %ml step %c1 : i64 {
          %x = func.call @ld8(%sp, %k) : (!llvm.ptr, i64) -> i64
          func.call @st8(%dp, %k, %x) : (!llvm.ptr, i64, i64) -> ()
        }
      }
    }
    return
  }

  // Executes one sequence (3.1.1.4): ll literals from lit[lp], then the
  // match.  The dictionary content dcp[0, dcl) precedes the frame's output
  // (RFC 8878 section 5): a match whose offset reaches before fstart copies
  // its first bytes from the content's end, the rest from the frame.
  // Returns the new output position or an error.
  func.func private @exec_seq(%dst: !llvm.ptr, %cap: i64, %fstart: i64, %lim: i64, %op: i64, %lit: !llvm.ptr,
                              %lp: i64, %nlit: i64, %ll: i64, %ml: i64, %off: i64, %dcp: !llvm.ptr, %dcl: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c16 = arith.constant 16 : i64
    %cm1 = arith.constant -1 : i64
    %cm3 = arith.constant -3 : i64
    %cm5 = arith.constant -5 : i64
    %cm6 = arith.constant -6 : i64
    %avail = arith.subi %nlit, %lp : i64
    %mpos = arith.addi %op, %ll : i64
    %e = arith.addi %mpos, %ml : i64
    %nolit = arith.cmpi sgt, %ll, %avail : i64
    %zoff = arith.cmpi eq, %off, %c0 : i64
    %bad5 = arith.ori %nolit, %zoff : i1
    %blk = arith.cmpi sgt, %e, %lim : i64
    %full = arith.cmpi sgt, %e, %cap : i64
    %back = arith.subi %mpos, %fstart : i64
    %hist = arith.addi %back, %dcl : i64
    %early = arith.cmpi ugt, %off, %hist : i64
    %x1 = arith.select %early, %cm6, %c0 : i64
    %x2 = arith.select %full, %cm1, %x1 : i64
    %x3 = arith.select %blk, %cm3, %x2 : i64
    %x4 = arith.select %bad5, %cm5, %x3 : i64
    %ok = arith.cmpi eq, %x4, %c0 : i64
    %r = scf.if %ok -> (i64) {
      %dp = llvm.getelementptr %dst[%op] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %lsrc = llvm.getelementptr %lit[%lp] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %m16 = arith.addi %mpos, %c16 : i64
      %slack = arith.cmpi sle, %m16, %cap : i64
      scf.if %slack {
        func.call @wild(%dp, %lsrc, %ll) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      } else {
        %u = llvm.call @memcpy(%dp, %lsrc, %ll) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      }
      %indict = arith.cmpi ugt, %off, %back : i64
      scf.if %indict {
        %over = arith.subi %off, %back : i64
        %n1 = arith.minui %over, %ml : i64
        %from = arith.subi %dcl, %over : i64
        %mp = llvm.getelementptr %dst[%mpos] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %dsrc = llvm.getelementptr %dcp[%from] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %u = llvm.call @memcpy(%mp, %dsrc, %n1) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        %m2 = arith.addi %mpos, %n1 : i64
        %rest = arith.subi %ml, %n1 : i64
        %more = arith.cmpi ne, %rest, %c0 : i64
        scf.if %more {
          func.call @copy_match(%dst, %cap, %m2, %off, %rest) : (!llvm.ptr, i64, i64, i64, i64) -> ()
        }
      } else {
        func.call @copy_match(%dst, %cap, %mpos, %off, %ml) : (!llvm.ptr, i64, i64, i64, i64) -> ()
      }
      scf.yield %e : i64
    } else {
      scf.yield %x4 : i64
    }
    return %r : i64
  }

  // Decodes and executes nseq sequences from the bitstream s[0, n)
  // (3.1.1.3.2.4): states initialised LL, OF, ML; per sequence the offset,
  // match length and literal length extra bits, then (except after the
  // last) the LL, ML, OF state updates.  Ends with the remaining literals.
  // lim is the block's output limit.  Returns the new output position.
  func.func private @sequences(%ws: !llvm.ptr, %dst: !llvm.ptr, %cap: i64, %fstart: i64, %op0: i64,
                               %s: !llvm.ptr, %n: i64, %nseq: i64, %nlit: i64, %lim: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c31 = arith.constant 31 : i64
    %c32 = arith.constant 32 : i64
    %c40 = arith.constant 40 : i64
    %c48 = arith.constant 48 : i64
    %c64 = arith.constant 64 : i64
    %c255 = arith.constant 255 : i64
    %clo = arith.constant 4294967295 : i64
    %cm5 = arith.constant -5 : i64
    %llt = layout.load %ws, @zstd_dws::@tables[%c0] : !llvm.ptr -> !llvm.ptr
    %oft = layout.load %ws, @zstd_dws::@tables[%c1] : !llvm.ptr -> !llvm.ptr
    %mlt = layout.load %ws, @zstd_dws::@tables[%c2] : !llvm.ptr -> !llvm.ptr
    %lit = layout.addr %ws, @zstd_dws::@lit : !llvm.ptr
    %dcp:2 = func.call @dict_history(%ws) : (!llvm.ptr) -> (!llvm.ptr, i64)
    %lll = layout.load %ws, @zstd_dws::@table_log[%c0] : !llvm.ptr -> i64
    %ofl = layout.load %ws, @zstd_dws::@table_log[%c1] : !llvm.ptr -> i64
    %mll = layout.load %ws, @zstd_dws::@table_log[%c2] : !llvm.ptr -> i64
    %i:3 = func.call @br_init(%s, %n) : (!llvm.ptr, i64) -> (i64, i64, i64)
    %bad = arith.cmpi slt, %i#2, %c0 : i64
    %res = scf.if %bad -> (i64) {
      scf.yield %cm5 : i64
    } else {
      %sl = func.call @br_bits(%i#1, %i#2, %lll) : (i64, i64, i64) -> i64
      %k1 = arith.addi %i#2, %lll : i64
      %so = func.call @br_bits(%i#1, %k1, %ofl) : (i64, i64, i64) -> i64
      %k2 = arith.addi %k1, %ofl : i64
      %sm = func.call @br_bits(%i#1, %k2, %mll) : (i64, i64, i64) -> i64
      %k3 = arith.addi %k2, %mll : i64
      %rl:3 = func.call @br_reload(%s, %n, %i#0, %i#1, %k3) : (!llvm.ptr, i64, i64, i64, i64) -> (i64, i64, i64)
      %r1 = layout.load %ws, @zstd_dws::@rep[%c0] : !llvm.ptr -> i64
      %r2 = layout.load %ws, @zstd_dws::@rep[%c1] : !llvm.ptr -> i64
      %r3 = layout.load %ws, @zstd_dws::@rep[%c2] : !llvm.ptr -> i64
      %L:13 = scf.while (%q = %c0, %xl = %sl, %xo = %so, %xm = %sm, %pt = %rl#0, %ct = %rl#1, %cs = %rl#2,
                         %op = %op0, %lp = %c0, %a1 = %r1, %a2 = %r2, %a3 = %r3, %err = %c0)
          : (i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64)
         -> (i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64) {
        %more = arith.cmpi slt, %q, %nseq : i64
        %ok = arith.cmpi eq, %err, %c0 : i64
        %go = arith.andi %more, %ok : i1
        scf.condition(%go) %q, %xl, %xo, %xm, %pt, %ct, %cs, %op, %lp, %a1, %a2, %a3, %err
            : i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64
      } do {
      ^bb0(%bq: i64, %bxl: i64, %bxo: i64, %bxm: i64, %bpt: i64, %bct: i64, %bcs: i64,
           %bop: i64, %blp: i64, %ba1: i64, %ba2: i64, %ba3: i64, %berr: i64):
        %le = func.call @ld64(%llt, %bxl) : (!llvm.ptr, i64) -> i64
        %oe = func.call @ld64(%oft, %bxo) : (!llvm.ptr, i64) -> i64
        %me = func.call @ld64(%mlt, %bxm) : (!llvm.ptr, i64) -> i64
        %le32 = arith.shrui %le, %c32 : i64
        %lla = arith.andi %le32, %c255 : i64
        %oe32 = arith.shrui %oe, %c32 : i64
        %ofa = arith.andi %oe32, %c255 : i64
        %me32 = arith.shrui %me, %c32 : i64
        %mla = arith.andi %me32, %c255 : i64
        %ofb = arith.andi %oe, %clo : i64
        %mlb = arith.andi %me, %clo : i64
        %llb = arith.andi %le, %clo : i64
        %ofx = func.call @br_bits(%bct, %bcs, %ofa) : (i64, i64, i64) -> i64
        %ov = arith.addi %ofb, %ofx : i64
        %d0 = arith.addi %bcs, %ofa : i64
        %tb0 = arith.addi %ofa, %mla : i64
        %tb = arith.addi %tb0, %lla : i64
        %wide = arith.cmpi sge, %tb, %c31 : i64
        %m:3 = scf.if %wide -> (i64, i64, i64) {
          %mr:3 = func.call @br_reload(%s, %n, %bpt, %bct, %d0) : (!llvm.ptr, i64, i64, i64, i64) -> (i64, i64, i64)
          scf.yield %mr#0, %mr#1, %mr#2 : i64, i64, i64
        } else {
          scf.yield %bpt, %bct, %d0 : i64, i64, i64
        }
        %mlx = func.call @br_bits(%m#1, %m#2, %mla) : (i64, i64, i64) -> i64
        %mlv = arith.addi %mlb, %mlx : i64
        %d1 = arith.addi %m#2, %mla : i64
        %llx = func.call @br_bits(%m#1, %d1, %lla) : (i64, i64, i64) -> i64
        %llv = arith.addi %llb, %llx : i64
        %d2 = arith.addi %d1, %lla : i64
        %rp:4 = func.call @rep(%ov, %llv, %ba1, %ba2, %ba3) : (i64, i64, i64, i64, i64) -> (i64, i64, i64, i64)
        %q1 = arith.addi %bq, %c1 : i64
        %notlast = arith.cmpi slt, %q1, %nseq : i64
        %u:6 = scf.if %notlast -> (i64, i64, i64, i64, i64, i64) {
          %l40 = arith.shrui %le, %c40 : i64
          %lnb = arith.andi %l40, %c255 : i64
          %lns = arith.shrui %le, %c48 : i64
          %m40 = arith.shrui %me, %c40 : i64
          %mnb = arith.andi %m40, %c255 : i64
          %mns = arith.shrui %me, %c48 : i64
          %o40 = arith.shrui %oe, %c40 : i64
          %onb = arith.andi %o40, %c255 : i64
          %ons = arith.shrui %oe, %c48 : i64
          %lv = func.call @br_bits(%m#1, %d2, %lnb) : (i64, i64, i64) -> i64
          %nl = arith.addi %lns, %lv : i64
          %d3 = arith.addi %d2, %lnb : i64
          %mv = func.call @br_bits(%m#1, %d3, %mnb) : (i64, i64, i64) -> i64
          %nm = arith.addi %mns, %mv : i64
          %d4 = arith.addi %d3, %mnb : i64
          %ovv = func.call @br_bits(%m#1, %d4, %onb) : (i64, i64, i64) -> i64
          %no = arith.addi %ons, %ovv : i64
          %d5 = arith.addi %d4, %onb : i64
          %ur:3 = func.call @br_reload(%s, %n, %m#0, %m#1, %d5) : (!llvm.ptr, i64, i64, i64, i64) -> (i64, i64, i64)
          scf.yield %nl, %nm, %no, %ur#0, %ur#1, %ur#2 : i64, i64, i64, i64, i64, i64
        } else {
          scf.yield %bxl, %bxm, %bxo, %m#0, %m#1, %d2 : i64, i64, i64, i64, i64, i64
        }
        %ovf = arith.cmpi sgt, %u#5, %c64 : i64
        %ex = scf.if %ovf -> (i64) {
          scf.yield %cm5 : i64
        } else {
          %x = func.call @exec_seq(%dst, %cap, %fstart, %lim, %bop, %lit, %blp, %nlit, %llv, %mlv, %rp#0, %dcp#0, %dcp#1)
              : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
          scf.yield %x : i64
        }
        %exbad = arith.cmpi slt, %ex, %c0 : i64
        %nop = arith.select %exbad, %bop, %ex : i64
        %nerr = arith.select %exbad, %ex, %c0 : i64
        %nlp = arith.addi %blp, %llv : i64
        scf.yield %q1, %u#0, %u#2, %u#1, %u#3, %u#4, %u#5, %nop, %nlp, %rp#1, %rp#2, %rp#3, %nerr
            : i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64
      }
      %failed = arith.cmpi ne, %L#12, %c0 : i64
      %out = scf.if %failed -> (i64) {
        scf.yield %L#12 : i64
      } else {
        %fl:3 = func.call @br_reload(%s, %n, %L#4, %L#5, %L#6) : (!llvm.ptr, i64, i64, i64, i64) -> (i64, i64, i64)
        %done = func.call @br_done(%fl#0, %fl#2) : (i64, i64) -> i1
        %o2 = scf.if %done -> (i64) {
          layout.store %L#9, %ws, @zstd_dws::@rep[%c0] : i64, !llvm.ptr
          layout.store %L#10, %ws, @zstd_dws::@rep[%c1] : i64, !llvm.ptr
          layout.store %L#11, %ws, @zstd_dws::@rep[%c2] : i64, !llvm.ptr
          %rest = arith.subi %nlit, %L#8 : i64
          %lsrc = llvm.getelementptr %lit[%L#8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %p = func.call @put(%dst, %cap, %lim, %L#7, %lsrc, %rest) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
          scf.yield %p : i64
        } else {
          scf.yield %cm5 : i64
        }
        scf.yield %o2 : i64
      }
      scf.yield %out : i64
    }
    return %res : i64
  }

  // Compressed block content s[ip, end) (3.1.1.3) decoded at dst[op].
  // Returns the new output position or an error.
  func.func private @block(%ws: !llvm.ptr, %dst: !llvm.ptr, %cap: i64, %fstart: i64, %op: i64,
                           %s: !llvm.ptr, %ip: i64, %end: i64, %bmax: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c128 = arith.constant 128 : i64
    %c255 = arith.constant 255 : i64
    %c32512 = arith.constant 32512 : i64
    %cm2 = arith.constant -2 : i64
    %cm3 = arith.constant -3 : i64
    %cm5 = arith.constant -5 : i64
    %lit = layout.addr %ws, @zstd_dws::@lit : !llvm.ptr
    %lim = arith.addi %op, %bmax : i64
    %lt:2 = func.call @literals(%ws, %s, %ip, %end, %bmax) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> (i64, i64)
    %lbad = arith.cmpi slt, %lt#1, %c0 : i64
    %r = scf.if %lbad -> (i64) {
      scf.yield %lt#1 : i64
    } else {
      %none = arith.cmpi sge, %lt#1, %end : i64
      %r2 = scf.if %none -> (i64) {
        scf.yield %cm2 : i64
      } else {
        // Number_of_Sequences: 1, 2 or 3 bytes.
        %b0 = func.call @ld8(%s, %lt#1) : (!llvm.ptr, i64) -> i64
        %small = arith.cmpi ult, %b0, %c128 : i64
        %mid = arith.cmpi ult, %b0, %c255 : i64
        %h23 = arith.select %mid, %c2, %c3 : i64
        %hlen = arith.select %small, %c1, %h23 : i64
        %avail = arith.subi %end, %lt#1 : i64
        %short = arith.cmpi sgt, %hlen, %avail : i64
        %r3 = scf.if %short -> (i64) {
          scf.yield %cm2 : i64
        } else {
          %p1 = arith.addi %lt#1, %c1 : i64
          %rest = arith.subi %hlen, %c1 : i64
          %tail = func.call @le(%s, %p1, %rest) : (!llvm.ptr, i64, i64) -> i64
          %hi = arith.subi %b0, %c128 : i64
          %his = arith.shli %hi, %c8 : i64
          %n2 = arith.addi %his, %tail : i64
          %n3 = arith.addi %tail, %c32512 : i64
          %n23 = arith.select %mid, %n2, %n3 : i64
          %nseq = arith.select %small, %b0, %n23 : i64
          %p2 = arith.addi %lt#1, %hlen : i64
          %zero = arith.cmpi eq, %nseq, %c0 : i64
          %r4 = scf.if %zero -> (i64) {
            %extra = arith.cmpi ne, %p2, %end : i64
            %r5 = scf.if %extra -> (i64) {
              scf.yield %cm5 : i64
            } else {
              %o = func.call @put(%dst, %cap, %lim, %op, %lit, %lt#0) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
              scf.yield %o : i64
            }
            scf.yield %r5 : i64
          } else {
            %nomode = arith.cmpi sge, %p2, %end : i64
            %r5 = scf.if %nomode -> (i64) {
              scf.yield %cm2 : i64
            } else {
              %modes = func.call @ld8(%s, %p2) : (!llvm.ptr, i64) -> i64
              %resv = arith.andi %modes, %c3 : i64
              %rbad = arith.cmpi ne, %resv, %c0 : i64
              %r6 = scf.if %rbad -> (i64) {
                scf.yield %cm3 : i64
              } else {
                %p3 = arith.addi %p2, %c1 : i64
                %mll = arith.shrui %modes, %c6 : i64
                %mo4 = arith.shrui %modes, %c4 : i64
                %mof = arith.andi %mo4, %c3 : i64
                %mm2 = arith.shrui %modes, %c2 : i64
                %mml = arith.andi %mm2, %c3 : i64
                %t1 = func.call @seq_table(%ws, %s, %p3, %end, %mll, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
                %t1bad = arith.cmpi slt, %t1, %c0 : i64
                %r7 = scf.if %t1bad -> (i64) {
                  scf.yield %t1 : i64
                } else {
                  %t2 = func.call @seq_table(%ws, %s, %t1, %end, %mof, %c1) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
                  %t2bad = arith.cmpi slt, %t2, %c0 : i64
                  %r8 = scf.if %t2bad -> (i64) {
                    scf.yield %t2 : i64
                  } else {
                    %t3 = func.call @seq_table(%ws, %s, %t2, %end, %mml, %c2) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
                    %t3bad = arith.cmpi slt, %t3, %c0 : i64
                    %r9 = scf.if %t3bad -> (i64) {
                      scf.yield %t3 : i64
                    } else {
                      %bs = llvm.getelementptr %s[%t3] : (!llvm.ptr, i64) -> !llvm.ptr, i8
                      %bn = arith.subi %end, %t3 : i64
                      %o = func.call @sequences(%ws, %dst, %cap, %fstart, %op, %bs, %bn, %nseq, %lt#0, %lim)
                          : (!llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64, i64, i64) -> i64
                      scf.yield %o : i64
                    }
                    scf.yield %r9 : i64
                  }
                  scf.yield %r8 : i64
                }
                scf.yield %r7 : i64
              }
              scf.yield %r6 : i64
            }
            scf.yield %r5 : i64
          }
          scf.yield %r4 : i64
        }
        scf.yield %r3 : i64
      }
      scf.yield %r2 : i64
    }
    return %r : i64
  }

  // ---- dictionaries (RFC 8878 section 5) ---------------------------------

  // Loads the call's dictionary (work area @dict, @dlen) into the frame
  // context.  A formatted dictionary (at least 8 bytes starting with magic
  // 0xEC30A437) is Magic | Dictionary_ID | Entropy_Tables | Content, the
  // tables being a Huffman tree description (4.2.1) then FSE table
  // descriptions (4.1.1) for offsets, match lengths and literal lengths,
  // then three u32le repeat offsets, each in 1..content size (zstd
  // ZSTD_loadDEntropy); they become the previous Huffman and FSE tables
  // (for Treeless literals and Repeat mode) and rep1..3.  Anything else is
  // raw content and leaves the context alone.  Returns the content offset
  // (0 for raw content) or -11 for a malformed formatted dictionary.
  func.func private @dict_load(%ws: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c12 = arith.constant 12 : i64
    %cm11 = arith.constant -11 : i64
    %cmagic = arith.constant 3962610743 : i64
    %false = arith.constant false
    %d = layout.load %ws, @zstd_dws::@dict : !llvm.ptr -> !llvm.ptr
    %n = layout.load %ws, @zstd_dws::@dlen : !llvm.ptr -> i64
    %big = arith.cmpi sge, %n, %c8 : i64
    %fmt = scf.if %big -> (i1) {
      %m = func.call @le(%d, %c0, %c4) : (!llvm.ptr, i64, i64) -> i64
      %is = arith.cmpi eq, %m, %cmagic : i64
      scf.yield %is : i1
    } else {
      scf.yield %false : i1
    }
    %r = scf.if %fmt -> (i64) {
      %h = func.call @huf_desc(%ws, %d, %c8, %n) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %hok = arith.cmpi sge, %h, %c0 : i64
      %t1 = scf.if %hok -> (i64) {
        %x = func.call @seq_table(%ws, %d, %h, %n, %c2, %c1) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
        scf.yield %x : i64
      } else {
        scf.yield %h : i64
      }
      %ok1 = arith.cmpi sge, %t1, %c0 : i64
      %t2 = scf.if %ok1 -> (i64) {
        %x = func.call @seq_table(%ws, %d, %t1, %n, %c2, %c2) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
        scf.yield %x : i64
      } else {
        scf.yield %t1 : i64
      }
      %ok2 = arith.cmpi sge, %t2, %c0 : i64
      %t3 = scf.if %ok2 -> (i64) {
        %x = func.call @seq_table(%ws, %d, %t2, %n, %c2, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
        scf.yield %x : i64
      } else {
        scf.yield %t2 : i64
      }
      %ok3 = arith.cmpi sge, %t3, %c0 : i64
      %pe = arith.addi %t3, %c12 : i64
      %fits = arith.cmpi sle, %pe, %n : i64
      %go = arith.andi %ok3, %fits : i1
      %r2 = scf.if %go -> (i64) {
        %content = arith.subi %n, %pe : i64
        %bad = scf.for %k = %c0 to %c12 step %c4 iter_args(%acc = %false) -> (i1) : i64 {
          %at = arith.addi %t3, %k : i64
          %v = func.call @le(%d, %at, %c4) : (!llvm.ptr, i64, i64) -> i64
          %zero = arith.cmpi eq, %v, %c0 : i64
          %far = arith.cmpi ugt, %v, %content : i64
          %b1 = arith.ori %zero, %far : i1
          %acc1 = arith.ori %acc, %b1 : i1
          %i = arith.shrui %k, %c2 : i64
          layout.store %v, %ws, @zstd_dws::@rep[%i] : i64, !llvm.ptr
          scf.yield %acc1 : i1
        }
        layout.store %c1, %ws, @zstd_dws::@huf_valid : i64, !llvm.ptr
        %o = arith.select %bad, %cm11, %pe : i64
        scf.yield %o : i64
      } else {
        scf.yield %cm11 : i64
      }
      scf.yield %r2 : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  // Frame context at the start of a frame (3.1.1.3, 3.1.1.5): no previous
  // tables and repeat offsets 1, 4, 8, then the formatted dictionary's
  // tables and offsets when the call has one.  Returns 0 or -11.
  func.func private @frame_reset(%ws: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %cm1 = arith.constant -1 : i64
    layout.store %c0, %ws, @zstd_dws::@huf_valid : i64, !llvm.ptr
    layout.store %cm1, %ws, @zstd_dws::@table_log[%c0] : i64, !llvm.ptr
    layout.store %cm1, %ws, @zstd_dws::@table_log[%c1] : i64, !llvm.ptr
    layout.store %cm1, %ws, @zstd_dws::@table_log[%c2] : i64, !llvm.ptr
    layout.store %c1, %ws, @zstd_dws::@rep[%c0] : i64, !llvm.ptr
    layout.store %c4, %ws, @zstd_dws::@rep[%c1] : i64, !llvm.ptr
    layout.store %c8, %ws, @zstd_dws::@rep[%c2] : i64, !llvm.ptr
    %co = layout.load %ws, @zstd_dws::@dict_content : !llvm.ptr -> i64
    %fmt = arith.cmpi sgt, %co, %c0 : i64
    %r = scf.if %fmt -> (i64) {
      %l = func.call @dict_load(%ws) : (!llvm.ptr) -> i64
      %bad = arith.cmpi slt, %l, %c0 : i64
      %o = arith.select %bad, %l, %c0 : i64
      scf.yield %o : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  // The dictionary content (pointer, length) preceding every frame's output;
  // length 0 without a dictionary.
  func.func private @dict_history(%ws: !llvm.ptr) -> (!llvm.ptr, i64) {
    %d = layout.load %ws, @zstd_dws::@dict : !llvm.ptr -> !llvm.ptr
    %n = layout.load %ws, @zstd_dws::@dlen : !llvm.ptr -> i64
    %co = layout.load %ws, @zstd_dws::@dict_content : !llvm.ptr -> i64
    %p = llvm.getelementptr %d[%co] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %len = arith.subi %n, %co : i64
    return %p, %len : !llvm.ptr, i64
  }

  // ---- frames (RFC 8878 3.1.1) --------------------------------------------

  // The Zstandard frame whose magic is at s[ip0], decoded at dst[op0].
  // Returns (new ip, new op); a negative new ip is an error.
  func.func private @frame(%ws: !llvm.ptr, %dst: !llvm.ptr, %cap: i64, %op0: i64, %s: !llvm.ptr, %len: i64, %ip0: i64) -> (i64, i64) {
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
    %c31 = arith.constant 31 : i64
    %c256 = arith.constant 256 : i64
    %c131072 = arith.constant 131072 : i64
    %clo = arith.constant 4294967295 : i64
    %cm1 = arith.constant -1 : i64
    %cm2 = arith.constant -2 : i64
    %cm3 = arith.constant -3 : i64
    %cm8 = arith.constant -8 : i64
    %cm9 = arith.constant -9 : i64
    %false = arith.constant false
    %true = arith.constant true
    %p = arith.addi %ip0, %c4 : i64
    %none = arith.cmpi sge, %p, %len : i64
    %res:2 = scf.if %none -> (i64, i64) {
      scf.yield %cm2, %op0 : i64, i64
    } else {
      %fhd = func.call @ld8(%s, %p) : (!llvm.ptr, i64) -> i64
      %p1 = arith.addi %p, %c1 : i64
      %resv = arith.andi %fhd, %c8 : i64
      %fcsf = arith.shrui %fhd, %c6 : i64
      %f5 = arith.shrui %fhd, %c5 : i64
      %ss = arith.andi %f5, %c1 : i64
      %f2 = arith.shrui %fhd, %c2 : i64
      %ck = arith.andi %f2, %c1 : i64
      %didf = arith.andi %fhd, %c3 : i64
      %single = arith.cmpi ne, %ss, %c0 : i64
      %wdn = arith.xori %ss, %c1 : i64
      %d4 = arith.cmpi eq, %didf, %c3 : i64
      %dsz = arith.select %d4, %c4, %didf : i64
      %f0 = arith.cmpi eq, %fcsf, %c0 : i64
      %fpow = arith.shli %c1, %fcsf : i64
      %fsz = arith.select %f0, %ss, %fpow : i64
      %h0 = arith.addi %wdn, %dsz : i64
      %hl = arith.addi %h0, %fsz : i64
      %avail = arith.subi %len, %p1 : i64
      %short = arith.cmpi sgt, %hl, %avail : i64
      %rbad = arith.cmpi ne, %resv, %c0 : i64
      %r2:2 = scf.if %rbad -> (i64, i64) {
        scf.yield %cm3, %op0 : i64, i64
      } else {
        %r3:2 = scf.if %short -> (i64, i64) {
          scf.yield %cm2, %op0 : i64, i64
        } else {
          // Window_Size = 2^(10 + exponent) * (1 + mantissa / 8).
          %wv:2 = scf.if %single -> (i64, i1) {
            scf.yield %c0, %false : i64, i1
          } else {
            %wd = func.call @ld8(%s, %p1) : (!llvm.ptr, i64) -> i64
            %wexp = arith.shrui %wd, %c3 : i64
            %wlog = arith.addi %wexp, %c10 : i64
            %wb = arith.shli %c1, %wlog : i64
            %wb8 = arith.shrui %wb, %c3 : i64
            %wm = arith.andi %wd, %c7 : i64
            %wa = arith.muli %wb8, %wm : i64
            %win = arith.addi %wb, %wa : i64
            %wbig = arith.cmpi ugt, %wlog, %c31 : i64
            scf.yield %win, %wbig : i64, i1
          }
          %pd = arith.addi %p1, %wdn : i64
          %did = func.call @le(%s, %pd, %dsz) : (!llvm.ptr, i64, i64) -> i64
          %pf = arith.addi %pd, %dsz : i64
          %fraw = func.call @le(%s, %pf, %fsz) : (!llvm.ptr, i64, i64) -> i64
          %f2b = arith.cmpi eq, %fsz, %c2 : i64
          %fplus = arith.addi %fraw, %c256 : i64
          %fcs = arith.select %f2b, %fplus, %fraw : i64
          %win2 = arith.select %single, %fcs, %wv#0 : i64
          %bmax = arith.minui %win2, %c131072 : i64
          %p2 = arith.addi %pf, %fsz : i64
          // A nonzero Dictionary_ID must name the call's dictionary.
          %dwant = layout.load %ws, @zstd_dws::@dict_id : !llvm.ptr -> i64
          %dnz = arith.cmpi ne, %did, %c0 : i64
          %dne = arith.cmpi ne, %did, %dwant : i64
          %dbad = arith.andi %dnz, %dne : i1
          %r4:2 = scf.if %wv#1 -> (i64, i64) {
            scf.yield %cm3, %op0 : i64, i64
          } else {
            %fr = func.call @frame_reset(%ws) : (!llvm.ptr) -> i64
            %ferr = arith.select %dbad, %cm9, %fr : i64
            %fbad = arith.cmpi slt, %ferr, %c0 : i64
            %r5:2 = scf.if %fbad -> (i64, i64) {
              scf.yield %ferr, %op0 : i64, i64
            } else {
              // Blocks (3.1.1.2): 3-byte header, Last_Block | type << 1 | size << 3.
              %B:4 = scf.while (%bip = %p2, %bop = %op0, %last = %false, %err = %c0) : (i64, i64, i1, i64) -> (i64, i64, i1, i64) {
                %nl = arith.xori %last, %true : i1
                %ok = arith.cmpi eq, %err, %c0 : i64
                %go = arith.andi %nl, %ok : i1
                scf.condition(%go) %bip, %bop, %last, %err : i64, i64, i1, i64
              } do {
              ^bb0(%wip: i64, %wop: i64, %wlast: i1, %werr: i64):
                %left = arith.subi %len, %wip : i64
                %nohdr = arith.cmpi slt, %left, %c3 : i64
                %nx:4 = scf.if %nohdr -> (i64, i64, i1, i64) {
                  scf.yield %wip, %wop, %wlast, %cm2 : i64, i64, i1, i64
                } else {
                  %bh = func.call @le(%s, %wip, %c3) : (!llvm.ptr, i64, i64) -> i64
                  %q = arith.addi %wip, %c3 : i64
                  %lb = arith.andi %bh, %c1 : i64
                  %isl = arith.cmpi ne, %lb, %c0 : i64
                  %bt1 = arith.shrui %bh, %c1 : i64
                  %bt = arith.andi %bt1, %c3 : i64
                  %bs = arith.shrui %bh, %c3 : i64
                  %bleft = arith.subi %len, %q : i64
                  %room = arith.subi %cap, %wop : i64
                  %isresv = arith.cmpi eq, %bt, %c3 : i64
                  %toobig = arith.cmpi ugt, %bs, %bmax : i64
                  %hbad = arith.ori %isresv, %toobig : i1
                  %y:3 = scf.if %hbad -> (i64, i64, i64) {
                    scf.yield %wip, %wop, %cm3 : i64, i64, i64
                  } else {
                    %israw = arith.cmpi eq, %bt, %c0 : i64
                    %isrle = arith.cmpi eq, %bt, %c1 : i64
                    %y2:3 = scf.if %israw -> (i64, i64, i64) {
                      %trunc = arith.cmpi sgt, %bs, %bleft : i64
                      %over = arith.cmpi sgt, %bs, %room : i64
                      %e1 = arith.select %over, %cm1, %c0 : i64
                      %e2 = arith.select %trunc, %cm2, %e1 : i64
                      %fine = arith.cmpi eq, %e2, %c0 : i64
                      scf.if %fine {
                        %dp = llvm.getelementptr %dst[%wop] : (!llvm.ptr, i64) -> !llvm.ptr, i8
                        %sp = llvm.getelementptr %s[%q] : (!llvm.ptr, i64) -> !llvm.ptr, i8
                        %u = llvm.call @memcpy(%dp, %sp, %bs) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
                      }
                      %nip = arith.addi %q, %bs : i64
                      %nop = arith.addi %wop, %bs : i64
                      scf.yield %nip, %nop, %e2 : i64, i64, i64
                    } else {
                      %y3:3 = scf.if %isrle -> (i64, i64, i64) {
                        %trunc = arith.cmpi slt, %bleft, %c1 : i64
                        %over = arith.cmpi sgt, %bs, %room : i64
                        %e1 = arith.select %over, %cm1, %c0 : i64
                        %e2 = arith.select %trunc, %cm2, %e1 : i64
                        %fine = arith.cmpi eq, %e2, %c0 : i64
                        scf.if %fine {
                          %dp = llvm.getelementptr %dst[%wop] : (!llvm.ptr, i64) -> !llvm.ptr, i8
                          %bv = func.call @ld8(%s, %q) : (!llvm.ptr, i64) -> i64
                          %b8 = arith.trunci %bv : i64 to i8
                          %u = llvm.call @memset(%dp, %b8, %bs) : (!llvm.ptr, i8, i64) -> !llvm.ptr
                        }
                        %nip = arith.addi %q, %c1 : i64
                        %nop = arith.addi %wop, %bs : i64
                        scf.yield %nip, %nop, %e2 : i64, i64, i64
                      } else {
                        %trunc = arith.cmpi sgt, %bs, %bleft : i64
                        %y4:3 = scf.if %trunc -> (i64, i64, i64) {
                          scf.yield %wip, %wop, %cm2 : i64, i64, i64
                        } else {
                          %bend = arith.addi %q, %bs : i64
                          %o = func.call @block(%ws, %dst, %cap, %op0, %wop, %s, %q, %bend, %bmax)
                              : (!llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64, i64) -> i64
                          %obad = arith.cmpi slt, %o, %c0 : i64
                          %e = arith.select %obad, %o, %c0 : i64
                          %nop = arith.select %obad, %wop, %o : i64
                          scf.yield %bend, %nop, %e : i64, i64, i64
                        }
                        scf.yield %y4#0, %y4#1, %y4#2 : i64, i64, i64
                      }
                      scf.yield %y3#0, %y3#1, %y3#2 : i64, i64, i64
                    }
                    scf.yield %y2#0, %y2#1, %y2#2 : i64, i64, i64
                  }
                  scf.yield %y#0, %y#1, %isl, %y#2 : i64, i64, i1, i64
                }
                scf.yield %nx#0, %nx#1, %nx#2, %nx#3 : i64, i64, i1, i64
              }
              %bfail = arith.cmpi ne, %B#3, %c0 : i64
              %r6:2 = scf.if %bfail -> (i64, i64) {
                scf.yield %B#3, %op0 : i64, i64
              } else {
                %got = arith.subi %B#1, %op0 : i64
                %hasf = arith.cmpi ne, %fsz, %c0 : i64
                %diff = arith.cmpi ne, %got, %fcs : i64
                %mismatch = arith.andi %hasf, %diff : i1
                %r7:2 = scf.if %mismatch -> (i64, i64) {
                  scf.yield %cm3, %op0 : i64, i64
                } else {
                  %hasck = arith.cmpi ne, %ck, %c0 : i64
                  %r8:2 = scf.if %hasck -> (i64, i64) {
                    %cleft = arith.subi %len, %B#0 : i64
                    %noc = arith.cmpi slt, %cleft, %c4 : i64
                    %r9:2 = scf.if %noc -> (i64, i64) {
                      scf.yield %cm2, %op0 : i64, i64
                    } else {
                      %fp = llvm.getelementptr %dst[%op0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
                      %h = llvm.call @xxh64(%fp, %got, %c0) : (!llvm.ptr, i64, i64) -> i64
                      %hl32 = arith.andi %h, %clo : i64
                      %want = func.call @le(%s, %B#0, %c4) : (!llvm.ptr, i64, i64) -> i64
                      %eq = arith.cmpi eq, %hl32, %want : i64
                      %nip = arith.addi %B#0, %c4 : i64
                      %o = arith.select %eq, %nip, %cm8 : i64
                      scf.yield %o, %B#1 : i64, i64
                    }
                    scf.yield %r9#0, %r9#1 : i64, i64
                  } else {
                    scf.yield %B#0, %B#1 : i64, i64
                  }
                  scf.yield %r8#0, %r8#1 : i64, i64
                }
                scf.yield %r7#0, %r7#1 : i64, i64
              }
              scf.yield %r6#0, %r6#1 : i64, i64
            }
            scf.yield %r5#0, %r5#1 : i64, i64
          }
          scf.yield %r4#0, %r4#1 : i64, i64
        }
        scf.yield %r3#0, %r3#1 : i64, i64
      }
      scf.yield %r2#0, %r2#1 : i64, i64
    }
    return %res#0, %res#1 : i64, i64
  }

  // All frames of s[0, len) (3.1): Zstandard frames are decoded, skippable
  // frames (3.1.2: magic 0x184D2A5?, u32le Frame_Size, payload) skipped.
  func.func private @frames(%ws: !llvm.ptr, %dst: !llvm.ptr, %cap: i64, %s: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %cm2 = arith.constant -2 : i64
    %cm3 = arith.constant -3 : i64
    %cmagic = arith.constant 4247762216 : i64
    %cskip = arith.constant 407710288 : i64
    %cskipm = arith.constant 4294967280 : i64
    %F:3 = scf.while (%ip = %c0, %op = %c0, %err = %c0) : (i64, i64, i64) -> (i64, i64, i64) {
      %ok = arith.cmpi eq, %err, %c0 : i64
      %more = arith.cmpi slt, %ip, %len : i64
      %go = arith.andi %ok, %more : i1
      scf.condition(%go) %ip, %op, %err : i64, i64, i64
    } do {
    ^bb0(%wip: i64, %wop: i64, %werr: i64):
      %left = arith.subi %len, %wip : i64
      %nomagic = arith.cmpi slt, %left, %c4 : i64
      %nx:3 = scf.if %nomagic -> (i64, i64, i64) {
        scf.yield %wip, %wop, %cm2 : i64, i64, i64
      } else {
        %magic = func.call @le(%s, %wip, %c4) : (!llvm.ptr, i64, i64) -> i64
        %mhi = arith.andi %magic, %cskipm : i64
        %skip = arith.cmpi eq, %mhi, %cskip : i64
        %y:3 = scf.if %skip -> (i64, i64, i64) {
          %nohdr = arith.cmpi slt, %left, %c8 : i64
          %y2:3 = scf.if %nohdr -> (i64, i64, i64) {
            scf.yield %wip, %wop, %cm2 : i64, i64, i64
          } else {
            %pz = arith.addi %wip, %c4 : i64
            %sz = func.call @le(%s, %pz, %c4) : (!llvm.ptr, i64, i64) -> i64
            %body = arith.subi %left, %c8 : i64
            %trunc = arith.cmpi sgt, %sz, %body : i64
            %e = arith.select %trunc, %cm2, %c0 : i64
            %pe = arith.addi %wip, %c8 : i64
            %nip = arith.addi %pe, %sz : i64
            scf.yield %nip, %wop, %e : i64, i64, i64
          }
          scf.yield %y2#0, %y2#1, %y2#2 : i64, i64, i64
        } else {
          %zstd = arith.cmpi eq, %magic, %cmagic : i64
          %y2:3 = scf.if %zstd -> (i64, i64, i64) {
            %fr:2 = func.call @frame(%ws, %dst, %cap, %wop, %s, %len, %wip)
                : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> (i64, i64)
            %fbad = arith.cmpi slt, %fr#0, %c0 : i64
            %e = arith.select %fbad, %fr#0, %c0 : i64
            %nip = arith.select %fbad, %wip, %fr#0 : i64
            scf.yield %nip, %fr#1, %e : i64, i64, i64
          } else {
            scf.yield %wip, %wop, %cm3 : i64, i64, i64
          }
          scf.yield %y2#0, %y2#1, %y2#2 : i64, i64, i64
        }
        scf.yield %y#0, %y#1, %y#2 : i64, i64, i64
      }
      scf.yield %nx#0, %nx#1, %nx#2 : i64, i64, i64
    }
    %failed = arith.cmpi ne, %F#2, %c0 : i64
    %r = arith.select %failed, %F#2, %F#1 : i64
    return %r : i64
  }

  // Decodes src with the dictionary dict[0, dlen) (dlen 0: none) through a
  // work area (the CPU's cached decoder workspace).
  func.func private @decode(%dst: !llvm.ptr, %cap: i64, %src: !llvm.ptr, %len: i64, %dict: !llvm.ptr, %dlen: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c4 = arith.constant 4 : i64
    %cm7 = arith.constant -7 : i64
    %wsize = layout.size @zstd_dws
    %kind = layout.constant @CWS_ZDEC
    %ws = llvm.call @codec_ws_get(%kind, %wsize) : (i64, i64) -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %nomem = llvm.icmp "eq" %ws, %null : !llvm.ptr
    %r = scf.if %nomem -> (i64) {
      scf.yield %cm7 : i64
    } else {
      layout.store %dict, %ws, @zstd_dws::@dict : !llvm.ptr, !llvm.ptr
      layout.store %dlen, %ws, @zstd_dws::@dlen : i64, !llvm.ptr
      layout.store %c0, %ws, @zstd_dws::@dict_id : i64, !llvm.ptr
      layout.store %c0, %ws, @zstd_dws::@dict_content : i64, !llvm.ptr
      %co = func.call @dict_load(%ws) : (!llvm.ptr) -> i64
      %bad = arith.cmpi slt, %co, %c0 : i64
      %n = scf.if %bad -> (i64) {
        scf.yield %co : i64
      } else {
        %fmt = arith.cmpi sgt, %co, %c0 : i64
        %id = scf.if %fmt -> (i64) {
          %v = func.call @le(%dict, %c4, %c4) : (!llvm.ptr, i64, i64) -> i64
          scf.yield %v : i64
        } else {
          scf.yield %c0 : i64
        }
        layout.store %id, %ws, @zstd_dws::@dict_id : i64, !llvm.ptr
        layout.store %co, %ws, @zstd_dws::@dict_content : i64, !llvm.ptr
        %f = func.call @frames(%ws, %dst, %cap, %src, %len) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
        scf.yield %f : i64
      }
      llvm.call @codec_ws_put(%kind, %ws) : (i64, !llvm.ptr) -> ()
      scf.yield %n : i64
    }
    return %r : i64
  }

  // The extent of the frame at ip: (next ip, Frame_Content_Size, kind)
  // with kind 0 a Zstandard frame that states its content size, 1 a
  // skippable frame, -1 anything else (no content size, truncated or
  // malformed: the serial decoder reports it).  Reads headers and block
  // headers only.
  func.func private @frame_extent(%s: !llvm.ptr, %len: i64, %ip: i64) -> (i64, i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c256 = arith.constant 256 : i64
    %cm1 = arith.constant -1 : i64
    %cmagic = arith.constant 4247762216 : i64
    %cskip = arith.constant 407710288 : i64
    %cskipm = arith.constant 4294967280 : i64
    %left = arith.subi %len, %ip : i64
    %hasm = arith.cmpi sge, %left, %c8 : i64
    %r:3 = scf.if %hasm -> (i64, i64, i64) {
      %magic = func.call @le(%s, %ip, %c4) : (!llvm.ptr, i64, i64) -> i64
      %mhi = arith.andi %magic, %cskipm : i64
      %skip = arith.cmpi eq, %mhi, %cskip : i64
      %x:3 = scf.if %skip -> (i64, i64, i64) {
        %pz = arith.addi %ip, %c4 : i64
        %sz = func.call @le(%s, %pz, %c4) : (!llvm.ptr, i64, i64) -> i64
        %body = arith.subi %left, %c8 : i64
        %trunc = arith.cmpi sgt, %sz, %body : i64
        %pe = arith.addi %ip, %c8 : i64
        %nip = arith.addi %pe, %sz : i64
        %k = arith.select %trunc, %cm1, %c1 : i64
        scf.yield %nip, %c0, %k : i64, i64, i64
      } else {
        %zstd = arith.cmpi eq, %magic, %cmagic : i64
        %y:3 = scf.if %zstd -> (i64, i64, i64) {
          %p = arith.addi %ip, %c4 : i64
          %fhd = func.call @ld8(%s, %p) : (!llvm.ptr, i64) -> i64
          %p1 = arith.addi %p, %c1 : i64
          %fcsf = arith.shrui %fhd, %c6 : i64
          %f5 = arith.shrui %fhd, %c5 : i64
          %ss = arith.andi %f5, %c1 : i64
          %f2 = arith.shrui %fhd, %c2 : i64
          %ck = arith.andi %f2, %c1 : i64
          %didf = arith.andi %fhd, %c3 : i64
          %wdn = arith.xori %ss, %c1 : i64
          %d4 = arith.cmpi eq, %didf, %c3 : i64
          %dsz = arith.select %d4, %c4, %didf : i64
          %f0 = arith.cmpi eq, %fcsf, %c0 : i64
          %fpow = arith.shli %c1, %fcsf : i64
          %fsz = arith.select %f0, %ss, %fpow : i64
          %h0 = arith.addi %wdn, %dsz : i64
          %hl = arith.addi %h0, %fsz : i64
          %pd = arith.addi %p1, %wdn : i64
          %pf = arith.addi %pd, %dsz : i64
          %p2 = arith.addi %pf, %fsz : i64
          %hok = arith.cmpi sle, %p2, %len : i64
          %hasfcs = arith.cmpi ne, %fsz, %c0 : i64
          %go = arith.andi %hok, %hasfcs : i1
          %z:3 = scf.if %go -> (i64, i64, i64) {
            %fraw = func.call @le(%s, %pf, %fsz) : (!llvm.ptr, i64, i64) -> i64
            %f2b = arith.cmpi eq, %fsz, %c2 : i64
            %fplus = arith.addi %fraw, %c256 : i64
            %fcs = arith.select %f2b, %fplus, %fraw : i64
            // Blocks: (position, last seen, bad).
            %t = arith.constant true
            %f = arith.constant false
            %b:3 = scf.while (%q = %p2, %last = %f, %bad = %f) : (i64, i1, i1) -> (i64, i1, i1) {
              %nl = arith.xori %last, %t : i1
              %nb = arith.xori %bad, %t : i1
              %more = arith.andi %nl, %nb : i1
              scf.condition(%more) %q, %last, %bad : i64, i1, i1
            } do {
            ^bb0(%q: i64, %last: i1, %bad: i1):
              %q3 = arith.addi %q, %c3 : i64
              %fits = arith.cmpi sle, %q3, %len : i64
              %o:3 = scf.if %fits -> (i64, i1, i1) {
                %bh = func.call @le(%s, %q, %c3) : (!llvm.ptr, i64, i64) -> i64
                %lb = arith.andi %bh, %c1 : i64
                %isl = arith.cmpi ne, %lb, %c0 : i64
                %bt0 = arith.shrui %bh, %c1 : i64
                %bt = arith.andi %bt0, %c3 : i64
                %bs = arith.shrui %bh, %c3 : i64
                %rle = arith.cmpi eq, %bt, %c1 : i64
                %res3 = arith.cmpi eq, %bt, %c3 : i64
                %clen = arith.select %rle, %c1, %bs : i64
                %qn = arith.addi %q3, %clen : i64
                %past = arith.cmpi sgt, %qn, %len : i64
                %bb = arith.ori %res3, %past : i1
                scf.yield %qn, %isl, %bb : i64, i1, i1
              } else {
                scf.yield %q, %last, %t : i64, i1, i1
              }
              scf.yield %o#0, %o#1, %o#2 : i64, i1, i1
            }
            %cks = arith.muli %ck, %c4 : i64
            %end = arith.addi %b#0, %cks : i64
            %past = arith.cmpi sgt, %end, %len : i64
            %bad = arith.ori %b#2, %past : i1
            %k = arith.select %bad, %cm1, %c0 : i64
            scf.yield %end, %fcs, %k : i64, i64, i64
          } else {
            scf.yield %len, %c0, %cm1 : i64, i64, i64
          }
          scf.yield %z#0, %z#1, %z#2 : i64, i64, i64
        } else {
          scf.yield %len, %c0, %cm1 : i64, i64, i64
        }
        scf.yield %y#0, %y#1, %y#2 : i64, i64, i64
      }
      scf.yield %x#0, %x#1, %x#2 : i64, i64, i64
    } else {
      scf.yield %len, %c0, %cm1 : i64, i64, i64
    }
    return %r#0, %r#1, %r#2 : i64, i64, i64
  }

  // The frame plan of s[0, len): (Zstandard frames, total content size),
  // writing (src offset, src length, dst offset, content size) per frame
  // to plan when non-null; frames -1 when some frame is not of kind 0/1
  // (the serial decoder takes the input).
  func.func private @frame_plan(%s: !llvm.ptr, %len: i64, %plan: !llvm.ptr) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %cm1 = arith.constant -1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %want = llvm.icmp "ne" %plan, %null : !llvm.ptr
    %r:3 = scf.while (%ip = %c0, %nf = %c0, %tot = %c0) : (i64, i64, i64) -> (i64, i64, i64) {
      %more = arith.cmpi slt, %ip, %len : i64
      %ok = arith.cmpi sge, %nf, %c0 : i64
      %go = arith.andi %more, %ok : i1
      scf.condition(%go) %ip, %nf, %tot : i64, i64, i64
    } do {
    ^bb0(%ip: i64, %nf: i64, %tot: i64):
      %e:3 = func.call @frame_extent(%s, %len, %ip) : (!llvm.ptr, i64, i64) -> (i64, i64, i64)
      %bad = arith.cmpi slt, %e#2, %c0 : i64
      %isz = arith.cmpi eq, %e#2, %c0 : i64
      scf.if %isz {
        scf.if %want {
          %k4 = arith.muli %nf, %c4 : i64
          %k41 = arith.addi %k4, %c1 : i64
          %k42 = arith.addi %k4, %c2 : i64
          %k43 = arith.addi %k4, %c3 : i64
          %slen = arith.subi %e#0, %ip : i64
          func.call @st64(%plan, %k4, %ip) : (!llvm.ptr, i64, i64) -> ()
          func.call @st64(%plan, %k41, %slen) : (!llvm.ptr, i64, i64) -> ()
          func.call @st64(%plan, %k42, %tot) : (!llvm.ptr, i64, i64) -> ()
          func.call @st64(%plan, %k43, %e#1) : (!llvm.ptr, i64, i64) -> ()
        }
      }
      %inc = arith.extui %isz : i1 to i64
      %nf1 = arith.addi %nf, %inc : i64
      %nf2 = arith.select %bad, %cm1, %nf1 : i64
      %add = arith.select %isz, %e#1, %c0 : i64
      %tot1 = arith.addi %tot, %add : i64
      scf.yield %e#0, %nf2, %tot1 : i64, i64, i64
    }
    return %r#1, %r#2 : i64, i64
  }

  // Frame-parallel decoding (header): -100 when the input does not
  // qualify (the caller decodes serially).
  func.func private @decode_par(%dst: !llvm.ptr, %cap: i64, %src: !llvm.ptr, %len: i64, %dict: !llvm.ptr, %dlen: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %cm3 = arith.constant -3 : i64
    %cm7 = arith.constant -7 : i64
    %no = arith.constant -100 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %min = layout.constant @ZSTD_DEC_PAR_MIN
    %pl:2 = func.call @frame_plan(%src, %len, %null) : (!llvm.ptr, i64, !llvm.ptr) -> (i64, i64)
    %several = arith.cmpi sge, %pl#0, %c2 : i64
    %big = arith.cmpi uge, %pl#1, %min : i64
    %fits = arith.cmpi ule, %pl#1, %cap : i64
    %q0 = arith.andi %several, %big : i1
    %q = arith.andi %q0, %fits : i1
    %r = scf.if %q -> (i64) {
      %pb0 = arith.muli %pl#0, %c4 : i64
      %pb = arith.muli %pb0, %c8 : i64
      %rb = arith.muli %pl#0, %c8 : i64
      %plan = llvm.call @alloc(%pb) : (i64) -> !llvm.ptr
      %res = llvm.call @alloc(%rb) : (i64) -> !llvm.ptr
      %n0 = llvm.icmp "eq" %plan, %null : !llvm.ptr
      %n1 = llvm.icmp "eq" %res, %null : !llvm.ptr
      %oom = arith.ori %n0, %n1 : i1
      %x = scf.if %oom -> (i64) {
        scf.yield %cm7 : i64
      } else {
        %again:2 = func.call @frame_plan(%src, %len, %plan) : (!llvm.ptr, i64, !llvm.ptr) -> (i64, i64)
        work.parallel_for %c0 to %pl#0 grain %c1 {
        ^bb0(%k: i64):
          %k4 = arith.muli %k, %c4 : i64
          %k41 = arith.addi %k4, %c1 : i64
          %k42 = arith.addi %k4, %c2 : i64
          %k43 = arith.addi %k4, %c3 : i64
          %so = func.call @ld64(%plan, %k4) : (!llvm.ptr, i64) -> i64
          %sl = func.call @ld64(%plan, %k41) : (!llvm.ptr, i64) -> i64
          %dof = func.call @ld64(%plan, %k42) : (!llvm.ptr, i64) -> i64
          %fcs = func.call @ld64(%plan, %k43) : (!llvm.ptr, i64) -> i64
          %sp = llvm.getelementptr %src[%so] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %dp = llvm.getelementptr %dst[%dof] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %got = func.call @decode(%dp, %fcs, %sp, %sl, %dict, %dlen) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
          // A frame decodes to its content size or reports its error.
          %neg = arith.cmpi slt, %got, %c0 : i64
          %exact = arith.cmpi eq, %got, %fcs : i64
          %v0 = arith.select %exact, %c0, %cm3 : i64
          %v = arith.select %neg, %got, %v0 : i64
          func.call @st64(%res, %k, %v) : (!llvm.ptr, i64, i64) -> ()
          work.parallel_yield
        }
        %first = scf.for %k = %c0 to %pl#0 step %c1 iter_args(%e = %c0) -> (i64) : i64 {
          %v = func.call @ld64(%res, %k) : (!llvm.ptr, i64) -> i64
          %none = arith.cmpi eq, %e, %c0 : i64
          %e1 = arith.select %none, %v, %e : i64
          scf.yield %e1 : i64
        }
        // Any failure: the serial decoder reports it exactly (-100).
        %ok = arith.cmpi eq, %first, %c0 : i64
        %y = arith.select %ok, %pl#1, %no : i64
        scf.yield %y : i64
      }
      llvm.call @free(%plan) : (!llvm.ptr) -> ()
      llvm.call @free(%res) : (!llvm.ptr) -> ()
      scf.yield %x : i64
    } else {
      scf.yield %no : i64
    }
    return %r : i64
  }

  // decode, or decode_par when it qualifies and the caller may block.
  func.func private @decode_any(%dst: !llvm.ptr, %cap: i64, %src: !llvm.ptr, %len: i64, %dict: !llvm.ptr, %dlen: i64) -> i64 {
    %no = arith.constant -100 : i64
    %min = layout.constant @ZSTD_DEC_PAR_MIN
    %c4 = arith.constant 4 : i64
    // A source that small cannot hold @ZSTD_DEC_PAR_MIN bytes of frames
    // worth splitting unless it compresses well; the plan pass decides.
    %some = arith.cmpi uge, %len, %c4 : i64
    %par = scf.if %some -> (i1) {
      %m = llvm.call @sched_may_block() : () -> i1
      scf.yield %m : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    %p = scf.if %par -> (i64) {
      %x = func.call @decode_par(%dst, %cap, %src, %len, %dict, %dlen) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %no : i64
    }
    %serial = arith.cmpi eq, %p, %no : i64
    %r = scf.if %serial -> (i64) {
      %x = func.call @decode(%dst, %cap, %src, %len, %dict, %dlen) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %p : i64
    }
    return %r : i64
  }

  func.func @zstd_decode(%dst: !llvm.ptr, %cap: i64, %src: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %r = func.call @decode_any(%dst, %cap, %src, %len, %null, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  func.func @zstd_decompress_dict(%dst: !llvm.ptr, %cap: i64, %src: !llvm.ptr, %len: i64, %dict: !llvm.ptr, %dlen: i64) -> i64 {
    %r = func.call @decode_any(%dst, %cap, %src, %len, %dict, %dlen) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  func.func @zstd_dict_parse(%dict: !llvm.ptr, %dlen: i64, %rep: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %cm7 = arith.constant -7 : i64
    %wsize = layout.size @zstd_dws
    %kind = layout.constant @CWS_ZDEC
    %ws = llvm.call @codec_ws_get(%kind, %wsize) : (i64, i64) -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %nomem = llvm.icmp "eq" %ws, %null : !llvm.ptr
    %r = scf.if %nomem -> (i64) {
      scf.yield %cm7 : i64
    } else {
      layout.store %dict, %ws, @zstd_dws::@dict : !llvm.ptr, !llvm.ptr
      layout.store %dlen, %ws, @zstd_dws::@dlen : i64, !llvm.ptr
      %co = func.call @dict_load(%ws) : (!llvm.ptr) -> i64
      %raw = arith.cmpi eq, %co, %c0 : i64
      %fmt = arith.cmpi sgt, %co, %c0 : i64
      scf.if %raw {
        func.call @st64(%rep, %c0, %c1) : (!llvm.ptr, i64, i64) -> ()
        func.call @st64(%rep, %c1, %c4) : (!llvm.ptr, i64, i64) -> ()
        func.call @st64(%rep, %c2, %c8) : (!llvm.ptr, i64, i64) -> ()
      }
      scf.if %fmt {
        scf.for %k = %c0 to %c3 step %c1 : i64 {
          %v = layout.load %ws, @zstd_dws::@rep[%k] : !llvm.ptr -> i64
          func.call @st64(%rep, %k, %v) : (!llvm.ptr, i64, i64) -> ()
        }
      }
      llvm.call @codec_ws_put(%kind, %ws) : (i64, !llvm.ptr) -> ()
      scf.yield %co : i64
    }
    return %r : i64
  }
}
