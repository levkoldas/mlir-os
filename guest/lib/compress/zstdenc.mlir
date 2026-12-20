// Zstandard (RFC 8878) compressor.
//
//   zstd_encode(dst, cap, src, len, level) -> frame bytes, or
//       -1 the frame does not fit in cap, -7 out of memory (also for a
//       frame of more than 0xFFFFFF00 bytes: match positions are 32-bit),
//       -10 level not in 1..22.  Emits one frame below @ZSTD_PAR_MIN bytes,
//       else one frame per @ZSTD_JOB-byte job (below): each frame has
//       Single_Segment_Flag set (no window descriptor), Frame_Content_Size
//       present, no dictionary, and a Content_Checksum (low 32 bits of
//       XXH64 seed 0, guest/lib/hash/xxh64).
//
//       Parallel form (zstd's contrib/pzstd: independent frames, so the
//       decoder can split them as well; zstd_decode's frame-parallel path):
//       from @ZSTD_PAR_MIN bytes on the input is cut into @ZSTD_JOB-byte
//       jobs encoded by work.parallel_for (each on its CPU's workspace)
//       into slots and concatenated in job order (a caller that may not
//       block runs the jobs in a loop: the frames never depend on it);
//       matches do not cross jobs (a ratio cost bounded by one window per
//       job).  The same applies to zstd_compress_dict, every frame carrying
//       the dictionary.  Measured (test_zstd_par_bench, level 3, method in
//       guest/layout/libpar.mlir; speedup = serial / parallel time by input
//       size): 2M 1.19, 4M 1.03, 8M 1.32, 16M 2.87. Crossover, the cutoff: 2
//       MiB, two jobs (@ZSTD_PAR_MIN).
//       Empty input encodes to a frame with one empty raw block.  Output is a
//       pure function of (src, len, level).  Every byte written is checked
//       against cap.
//   zstd_compress_dict(dst, cap, src, len, level, dict, dlen) -> frame
//       bytes, or the errors above and -11 malformed formatted dictionary
//       (zstd_dict_parse in zstd.mlir; -7 also when the dictionary content
//       plus len exceeds 0xFFFFFF00).  zstd_encode with the dictionary
//       dict[0, dlen) (RFC 8878 section 5; dlen 0 is zstd_encode): formatted
//       (magic 0xEC30A437) or raw content.  The frame header carries the
//       formatted dictionary's Dictionary_ID in the fewest of 1/2/4 bytes
//       (none for raw content or ID 0); decode with zstd_decompress_dict.
//       The parameters are those of a len + content-size input
//       (ZSTD_getCParams with dictSize), so the window spans the content;
//       the content is copied with src into one buffer and its positions are
//       indexed into the match finder's tables before the first block
//       (zstd_mf_load, ZSTD_loadDictionaryContent), so matches reach into
//       it; the repeat history starts from the dictionary's three offsets.
//       The dictionary's Huffman and FSE tables are not used: every block
//       describes fresh tables (or predefined/RLE modes) as without a
//       dictionary.  Output is a pure function of (src, len, level, dict).
//
// Format: RFC 8878 sections 3.1.1 (frame header 3.1.1.1, blocks 3.1.1.2,
// literals 3.1.1.3.1, sequences 3.1.1.3.2, sequence execution and repeat
// offsets 3.1.1.4-3.1.1.5, checksum 3.1.1), 4.1 (FSE table description and
// encoding) and 4.2 (Huffman tree description, weights, 1 and 4 streams).
// The design follows the reference compressor zstd v1.5.7 (lib/compress):
//
// Parameters (clevels.h, ZSTD_getCParams, ZSTD_adjustCParams_internal): the
// row of the srcSize tier (<= 16 KiB, <= 128 KiB, <= 256 KiB, larger) gives
// strategy, windowLog, chainLog, hashLog, searchLog, minMatch and
// targetLength; windowLog shrinks to the input size, hashLog to windowLog + 1
// and chainLog to the window cycle, so tables are proportional to small
// inputs.  Matches may reach anywhere in the window (whole input when it fits
// the level's window), across blocks.  Match finding and parsing (fast,
// dfast, greedy, lazy, lazy2, btlazy2, btopt, btultra, btultra2) live in
// zstdmatch.mlir (zstd_mf_block), which produces sequences with true
// distances; the block encoder converts them to Offset_Values against the
// decoder's repeat-offset history (repeat codes 1..3 with the ll == 0 shift
// and rep1 - 1, offset + 3 otherwise).
//
// Blocks (ZSTD_compressBlock_internal, ZSTD_compressBlock_splitBlock): the
// input is cut into blocks of at most 128 KiB.  For btopt and stronger with
// windowLog >= 17 the parsed block is split recursively at the sequence
// midpoint while the two halves encode smaller than the whole
// (ZSTD_deriveBlockSplits, at most 196 splits, >= 300 sequences per split,
// sizes measured by trial encoding).  Every (sub-)block is emitted as RLE when
// all its bytes are equal, compressed when strictly smaller than its size,
// raw otherwise; entropy tables and the repeat history are committed only
// for compressed blocks, so raw/RLE blocks leave the decoder state as the
// decoder sees it.
//
// Literals (zstd_compress_literals.c, huf_compress.c): raw, RLE or Huffman.
// Huffman code lengths are built optimally (HUF_buildTree over a count-sorted
// alphabet) and limited to 11 bits (HUF_setMaxHeight); the table log comes
// from FSE_optimalTableLog or, for btultra and up, from a search of depths
// (HUF_optimalTableLog).  The tree description uses FSE-compressed weights
// when smaller than half the symbol count, else direct 4-bit weights.  One
// stream below 256 literals, four streams with a jump table otherwise; the
// previous block's table is reused (treeless) when its estimate is not worse
// than a new table plus its description (or always for strategies below lazy
// with <= 1 KiB of literals).
//
// Sequences (zstd_compress_sequences.c, fse_compress.c): literal-length,
// match-length and offset codes with extra bits per RFC 8878 3.1.1.3.2.1.1;
// each of the three streams uses Predefined, RLE, FSE_Compressed or Repeat
// mode by ZSTD_selectEncodingType (cost estimates in 1/256 bits for lazy and
// up, the reference heuristics below).  FSE tables: FSE_optimalTableLog,
// FSE_normalizeCount (low-probability -1 counts from 2048 sequences, the
// FSE_normalizeM2 fallback), FSE_writeNCount and FSE_buildCTable; the
// bitstream interleaves the three states in ZSTD_encodeSequences order and
// ends with the padding bit.
//
// State (records in guest/layout/zstd.mlir): one encoder context
// @zstd_cctx, shared with zstdmatch.mlir, holds the parameters, the match
// finder tables, the block's sequence store {u32 lit_len, u32 match_len,
// u32 distance} and literals, the optimal parser's statistics, and the
// entropy state @zstd_es (repeat history, Huffman table, the three FSE tables
// as normalized counts) with two copies for trial encodings.  FSE tables are
// @zstd_ct, the Huffman work area @zstd_huf_ws, bit writers @zstd_bw.
//
// Workspace (the reference's ZSTD_cwksp): the parameters are set in a
// context on the stack, a measuring pass of alloc_all sums the 64-byte
// aligned sizes of every table and buffer, and one workspace of that size
// plus the context (and, with a dictionary, the content + len byte joined
// buffer) is taken from this CPU's cached encoder workspace (codecws.mlir,
// @CWS_ZENC); the tables are carved from it in a second pass, zeroed where
// the match finders and entropy stage need it.  A workspace large enough
// for the call is reused as is, so the steady state allocates nothing.
//
// Time: O(len) for the entropy stages and checksum plus the match finder's
// cost (see zstdmatch.mlir); a dictionary adds O(dlen) for parsing and
// indexing its content.  Space: the context (~250 KiB of block buffers for
// 128 KiB blocks, proportionally less for smaller inputs) plus the match
// finder tables of the adjusted parameters; with a dictionary, the joined
// buffer and zstd_dict_parse's 145 KiB decoder workspace; the 448-byte
// parameter context on the task stack.
module {
  llvm.func @codec_ws_get(i64, i64) -> !llvm.ptr
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @sched_may_block() -> i1
  llvm.func @codec_ws_put(i64, !llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @xxh64(!llvm.ptr, i64, i64) -> i64
  llvm.func @zstd_mf_block(!llvm.ptr, i64, i64) -> i64
  llvm.func @zstd_mf_load(!llvm.ptr, i64)
  llvm.func @zstd_dict_parse(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @zdict_id(!llvm.ptr, i64) -> i64
  llvm.mlir.global internal constant @CLEVELS(dense<[19, 12, 13, 1, 6, 1, 1, 19, 13, 14, 1, 7, 0, 1, 20, 15, 16, 1, 6, 0, 1, 21, 16, 17, 1, 5, 0, 2, 21, 18, 18, 1, 5, 0, 2, 21, 18, 19, 3, 5, 2, 3, 21, 18, 19, 3, 5, 4, 4, 21, 19, 20, 4, 5, 8, 4, 21, 19, 20, 4, 5, 16, 5, 22, 20, 21, 4, 5, 16, 5, 22, 21, 22, 5, 5, 16, 5, 22, 21, 22, 6, 5, 16, 5, 22, 22, 23, 6, 5, 32, 5, 22, 22, 22, 4, 5, 32, 6, 22, 22, 23, 5, 5, 32, 6, 22, 23, 23, 6, 5, 32, 6, 22, 22, 22, 5, 5, 48, 7, 23, 23, 22, 5, 4, 64, 7, 23, 23, 22, 6, 3, 64, 8, 23, 24, 22, 7, 3, 256, 9, 25, 25, 23, 7, 3, 256, 9, 26, 26, 24, 7, 3, 512, 9, 27, 27, 25, 9, 3, 999, 9, 18, 12, 13, 1, 5, 1, 1, 18, 13, 14, 1, 6, 0, 1, 18, 14, 14, 1, 5, 0, 2, 18, 16, 16, 1, 4, 0, 2, 18, 16, 17, 3, 5, 2, 3, 18, 17, 18, 5, 5, 2, 3, 18, 18, 19, 3, 5, 4, 4, 18, 18, 19, 4, 4, 4, 4, 18, 18, 19, 4, 4, 8, 5, 18, 18, 19, 5, 4, 8, 5, 18, 18, 19, 6, 4, 8, 5, 18, 18, 19, 5, 4, 12, 6, 18, 19, 19, 7, 4, 12, 6, 18, 18, 19, 4, 4, 16, 7, 18, 18, 19, 4, 3, 32, 7, 18, 18, 19, 6, 3, 128, 7, 18, 19, 19, 6, 3, 128, 8, 18, 19, 19, 8, 3, 256, 8, 18, 19, 19, 6, 3, 128, 9, 18, 19, 19, 8, 3, 256, 9, 18, 19, 19, 10, 3, 512, 9, 18, 19, 19, 12, 3, 512, 9, 18, 19, 19, 13, 3, 999, 9, 17, 12, 12, 1, 5, 1, 1, 17, 12, 13, 1, 6, 0, 1, 17, 13, 15, 1, 5, 0, 1, 17, 15, 16, 2, 5, 0, 2, 17, 17, 17, 2, 4, 0, 2, 17, 16, 17, 3, 4, 2, 3, 17, 16, 17, 3, 4, 4, 4, 17, 16, 17, 3, 4, 8, 5, 17, 16, 17, 4, 4, 8, 5, 17, 16, 17, 5, 4, 8, 5, 17, 16, 17, 6, 4, 8, 5, 17, 17, 17, 5, 4, 8, 6, 17, 18, 17, 7, 4, 12, 6, 17, 18, 17, 3, 4, 12, 7, 17, 18, 17, 4, 3, 32, 7, 17, 18, 17, 6, 3, 256, 7, 17, 18, 17, 6, 3, 128, 8, 17, 18, 17, 8, 3, 256, 8, 17, 18, 17, 10, 3, 512, 8, 17, 18, 17, 5, 3, 256, 9, 17, 18, 17, 7, 3, 512, 9, 17, 18, 17, 9, 3, 512, 9, 17, 18, 17, 11, 3, 999, 9, 14, 12, 13, 1, 5, 1, 1, 14, 14, 15, 1, 5, 0, 1, 14, 14, 15, 1, 4, 0, 1, 14, 14, 15, 2, 4, 0, 2, 14, 14, 14, 4, 4, 2, 3, 14, 14, 14, 3, 4, 4, 4, 14, 14, 14, 4, 4, 8, 5, 14, 14, 14, 6, 4, 8, 5, 14, 14, 14, 8, 4, 8, 5, 14, 15, 14, 5, 4, 8, 6, 14, 15, 14, 9, 4, 8, 6, 14, 15, 14, 3, 4, 12, 7, 14, 15, 14, 4, 3, 24, 7, 14, 15, 14, 5, 3, 32, 8, 14, 15, 15, 6, 3, 64, 8, 14, 15, 15, 7, 3, 256, 8, 14, 15, 15, 5, 3, 48, 9, 14, 15, 15, 6, 3, 128, 9, 14, 15, 15, 7, 3, 256, 9, 14, 15, 15, 8, 3, 256, 9, 14, 15, 15, 8, 3, 512, 9, 14, 15, 15, 9, 3, 512, 9, 14, 15, 15, 10, 3, 999, 9]> : tensor<644xi16>) : !llvm.array<644 x i16>
  llvm.mlir.global internal constant @INV_LOG256(dense<[0, 2048, 1792, 1642, 1536, 1453, 1386, 1329, 1280, 1236, 1197, 1162, 1130, 1100, 1073, 1047, 1024, 1001, 980, 960, 941, 923, 906, 889, 874, 859, 844, 830, 817, 804, 791, 779, 768, 756, 745, 734, 724, 714, 704, 694, 685, 676, 667, 658, 650, 642, 633, 626, 618, 610, 603, 595, 588, 581, 574, 567, 561, 554, 548, 542, 535, 529, 523, 517, 512, 506, 500, 495, 489, 484, 478, 473, 468, 463, 458, 453, 448, 443, 438, 434, 429, 424, 420, 415, 411, 407, 402, 398, 394, 390, 386, 382, 377, 373, 370, 366, 362, 358, 354, 350, 347, 343, 339, 336, 332, 329, 325, 322, 318, 315, 311, 308, 305, 302, 298, 295, 292, 289, 286, 282, 279, 276, 273, 270, 267, 264, 261, 258, 256, 253, 250, 247, 244, 241, 239, 236, 233, 230, 228, 225, 222, 220, 217, 215, 212, 209, 207, 204, 202, 199, 197, 194, 192, 190, 187, 185, 182, 180, 178, 175, 173, 171, 168, 166, 164, 162, 159, 157, 155, 153, 151, 149, 146, 144, 142, 140, 138, 136, 134, 132, 130, 128, 126, 123, 121, 119, 117, 115, 114, 112, 110, 108, 106, 104, 102, 100, 98, 96, 94, 93, 91, 89, 87, 85, 83, 82, 80, 78, 76, 74, 73, 71, 69, 67, 66, 64, 62, 61, 59, 57, 55, 54, 52, 50, 49, 47, 46, 44, 42, 41, 39, 37, 36, 34, 33, 31, 30, 28, 26, 25, 23, 22, 20, 19, 17, 16, 14, 13, 11, 10, 8, 7, 5, 4, 2, 1]> : tensor<256xi16>) : !llvm.array<256 x i16>
  llvm.mlir.global internal constant @LL_CODE(dense<[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 16, 17, 17, 18, 18, 19, 19, 20, 20, 20, 20, 21, 21, 21, 21, 22, 22, 22, 22, 22, 22, 22, 22, 23, 23, 23, 23, 23, 23, 23, 23, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24]> : tensor<64xi8>) : !llvm.array<64 x i8>
  llvm.mlir.global internal constant @ML_CODE(dense<[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 32, 33, 33, 34, 34, 35, 35, 36, 36, 36, 36, 37, 37, 37, 37, 38, 38, 38, 38, 38, 38, 38, 38, 39, 39, 39, 39, 39, 39, 39, 39, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 41, 41, 41, 41, 41, 41, 41, 41, 41, 41, 41, 41, 41, 41, 41, 41, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42]> : tensor<128xi8>) : !llvm.array<128 x i8>
  llvm.mlir.global internal constant @LL_BITS(dense<[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 3, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]> : tensor<36xi8>) : !llvm.array<36 x i8>
  llvm.mlir.global internal constant @ML_BITS(dense<[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 3, 3, 4, 4, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]> : tensor<53xi8>) : !llvm.array<53 x i8>
  llvm.mlir.global internal constant @LL_DEFNORM(dense<[4, 3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 2, 1, 1, 1, 1, 1, -1, -1, -1, -1]> : tensor<36xi16>) : !llvm.array<36 x i16>
  llvm.mlir.global internal constant @ML_DEFNORM(dense<[1, 4, 3, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1, -1, -1]> : tensor<53xi16>) : !llvm.array<53 x i16>
  llvm.mlir.global internal constant @OF_DEFNORM(dense<[1, 1, 1, 1, 1, 1, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1]> : tensor<29xi16>) : !llvm.array<29 x i16>
  llvm.mlir.global internal constant @RTB(dense<[0, 473195, 504333, 520860, 550000, 700000, 750000, 830000]> : tensor<8xi32>) : !llvm.array<8 x i32>

  func.func private @ld16(%p: !llvm.ptr, %i: i64) -> i64 {
    %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i16
    %v = llvm.load %a : !llvm.ptr -> i16
    %r = arith.extui %v : i16 to i64
    return %r : i64
  }

  func.func private @ld16s(%p: !llvm.ptr, %i: i64) -> i64 {
    %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i16
    %v = llvm.load %a : !llvm.ptr -> i16
    %r = arith.extsi %v : i16 to i64
    return %r : i64
  }

  func.func private @ld32(%p: !llvm.ptr, %i: i64) -> i64 {
    %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %v = llvm.load %a : !llvm.ptr -> i32
    %r = arith.extui %v : i32 to i64
    return %r : i64
  }

  func.func private @ld32s(%p: !llvm.ptr, %i: i64) -> i64 {
    %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %v = llvm.load %a : !llvm.ptr -> i32
    %r = arith.extsi %v : i32 to i64
    return %r : i64
  }

  func.func private @ld64(%p: !llvm.ptr, %i: i64) -> i64 {
    %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %a : !llvm.ptr -> i64
    return %v : i64
  }

  func.func private @ld8(%p: !llvm.ptr, %i: i64) -> i64 {
    %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v = llvm.load %a : !llvm.ptr -> i8
    %r = arith.extui %v : i8 to i64
    return %r : i64
  }

  func.func private @st16(%p: !llvm.ptr, %i: i64, %v: i64) {
    %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i16
    %t = arith.trunci %v : i64 to i16
    llvm.store %t, %a : i16, !llvm.ptr
    return
  }

  func.func private @st32(%p: !llvm.ptr, %i: i64, %v: i64) {
    %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %t = arith.trunci %v : i64 to i32
    llvm.store %t, %a : i32, !llvm.ptr
    return
  }

  func.func private @st64(%p: !llvm.ptr, %i: i64, %v: i64) {
    %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %v, %a : i64, !llvm.ptr
    return
  }

  func.func private @st8(%p: !llvm.ptr, %i: i64, %v: i64) {
    %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %t = arith.trunci %v : i64 to i8
    llvm.store %t, %a : i8, !llvm.ptr
    return
  }

  func.func private @wr16(%p: !llvm.ptr, %i: i64, %v: i64) {
    %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %t = arith.trunci %v : i64 to i16
    llvm.store %t, %a {alignment = 1 : i64} : i16, !llvm.ptr
    return
  }

  func.func private @wr32(%p: !llvm.ptr, %i: i64, %v: i64) {
    %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %t = arith.trunci %v : i64 to i32
    llvm.store %t, %a {alignment = 1 : i64} : i32, !llvm.ptr
    return
  }

  func.func private @wr64(%p: !llvm.ptr, %i: i64, %v: i64) {
    %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.store %v, %a {alignment = 1 : i64} : i64, !llvm.ptr
    return
  }

  // Index of the highest set bit of x (x > 0).
  func.func private @highbit(%x: i64) -> i64 {
    %c63 = arith.constant 63 : i64
    %t1 = math.ctlz %x : i64
    %t2 = arith.subi %c63, %t1 : i64
    return %t2 : i64
  }

  // ZSTD_LLcode.
  func.func private @ll_code(%ll: i64) -> i64 {
    %false = arith.constant false
    %c0 = arith.constant 0 : i64
    %c63 = arith.constant 63 : i64
    %c19 = arith.constant 19 : i64
    %true = arith.constant true
    %LL_CODE_addr = llvm.mlir.addressof @LL_CODE : !llvm.ptr
    %t1 = arith.cmpi sgt, %ll, %c63 : i64
    %if_1:2 = scf.if %t1 -> (i64, i1) {
      %t2 = func.call @highbit(%ll) : (i64) -> i64
      %rv0_1 = arith.addi %t2, %c19 : i64
      scf.yield %rv0_1, %true : i64, i1
    } else {
      scf.yield %c0, %false : i64, i1
    }
    %t3 = arith.xori %if_1#1, %true : i1
    %if_2:2 = scf.if %t3 -> (i64, i1) {
      %rv0_2 = func.call @ld8(%LL_CODE_addr, %ll) : (!llvm.ptr, i64) -> i64
      scf.yield %rv0_2, %true : i64, i1
    } else {
      scf.yield %if_1#0, %if_1#1 : i64, i1
    }
    return %if_2#0 : i64
  }

  // ZSTD_MLcode of match length - 3.
  func.func private @ml_code(%mlbase: i64) -> i64 {
    %false = arith.constant false
    %c0 = arith.constant 0 : i64
    %c127 = arith.constant 127 : i64
    %c36 = arith.constant 36 : i64
    %true = arith.constant true
    %ML_CODE_addr = llvm.mlir.addressof @ML_CODE : !llvm.ptr
    %t1 = arith.cmpi sgt, %mlbase, %c127 : i64
    %if_1:2 = scf.if %t1 -> (i64, i1) {
      %t2 = func.call @highbit(%mlbase) : (i64) -> i64
      %rv0_1 = arith.addi %t2, %c36 : i64
      scf.yield %rv0_1, %true : i64, i1
    } else {
      scf.yield %c0, %false : i64, i1
    }
    %t3 = arith.xori %if_1#1, %true : i1
    %if_2:2 = scf.if %t3 -> (i64, i1) {
      %rv0_2 = func.call @ld8(%ML_CODE_addr, %mlbase) : (!llvm.ptr, i64) -> i64
      scf.yield %rv0_2, %true : i64, i1
    } else {
      scf.yield %if_1#0, %if_1#1 : i64, i1
    }
    return %if_2#0 : i64
  }

  // Histogram of the n bytes at p into count[0, nsym); returns (highest
  // present symbol, largest count).
  func.func private @hist(%count: !llvm.ptr, %nsym: i64, %p: !llvm.ptr, %n: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    scf.for %s_1 = %c0 to %nsym step %c1 : i64 {
      func.call @st32(%count, %s_1, %c0) : (!llvm.ptr, i64, i64) -> ()
    }
    scf.for %i_1 = %c0 to %n step %c1 : i64 {
      %c_1 = func.call @ld8(%p, %i_1) : (!llvm.ptr, i64) -> i64
      func.call @hist_add(%count, %c_1) : (!llvm.ptr, i64) -> ()
    }
    %summary:2 = func.call @hist_summary(%count, %nsym) : (!llvm.ptr, i64) -> (i64, i64)
    return %summary#0, %summary#1 : i64, i64
  }

  func.func private @hist_add(%count: !llvm.ptr, %symbol: i64) {
    %c1 = arith.constant 1 : i64
    %v = func.call @ld32(%count, %symbol) : (!llvm.ptr, i64) -> i64
    %inc = arith.addi %v, %c1 : i64
    func.call @st32(%count, %symbol, %inc) : (!llvm.ptr, i64, i64) -> ()
    return
  }

  func.func private @hist_summary(%count: !llvm.ptr, %nsym: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %f_1:2 = scf.for %s_2 = %c0 to %nsym step %c1 iter_args(%maxs_1 = %c0, %big_1 = %c0) -> (i64, i64) : i64 {
      %v_1 = func.call @ld32(%count, %s_2) : (!llvm.ptr, i64) -> i64
      %t3 = arith.cmpi sgt, %v_1, %c0 : i64
      %maxs_2 = scf.if %t3 -> (i64) {
        scf.yield %s_2 : i64
      } else {
        scf.yield %maxs_1 : i64
      }
      %big_2 = arith.maxsi %big_1, %v_1 : i64
      scf.yield %maxs_2, %big_2 : i64, i64
    }
    return %f_1#0, %f_1#1 : i64, i64
  }

  // Forward-written bitstream (RFC 8878 4.1: read backward by the decoder).
  func.func private @bw_init(%bw: !llvm.ptr, %buf: !llvm.ptr, %cap: i64) {
    %c0 = arith.constant 0 : i64
    layout.store %buf, %bw, @zstd_bw::@buf : !llvm.ptr, !llvm.ptr
    layout.store %c0, %bw, @zstd_bw::@pos : i64, !llvm.ptr
    layout.store %cap, %bw, @zstd_bw::@cap : i64, !llvm.ptr
    layout.store %c0, %bw, @zstd_bw::@acc : i64, !llvm.ptr
    layout.store %c0, %bw, @zstd_bw::@nb : i64, !llvm.ptr
    layout.store %c0, %bw, @zstd_bw::@ovf : i64, !llvm.ptr
    return
  }

  // Append the low n (<= 32) bits of v.
  func.func private @bw_add(%bw: !llvm.ptr, %v: i64, %n: i64) {
    %c1 = arith.constant 1 : i64
    %c32 = arith.constant 32 : i64
    %c4 = arith.constant 4 : i64
    %nb_1 = layout.load %bw, @zstd_bw::@nb : !llvm.ptr -> i64
    %t1 = layout.load %bw, @zstd_bw::@acc : !llvm.ptr -> i64
    %t2 = arith.shli %c1, %n : i64
    %t3 = arith.subi %t2, %c1 : i64
    %t4 = arith.andi %v, %t3 : i64
    %t5 = arith.shli %t4, %nb_1 : i64
    %acc_1 = arith.ori %t1, %t5 : i64
    %nb_2 = arith.addi %nb_1, %n : i64
    %t6 = arith.cmpi sge, %nb_2, %c32 : i64
    %if_1:2 = scf.if %t6 -> (i64, i64) {
      %pos_1 = layout.load %bw, @zstd_bw::@pos : !llvm.ptr -> i64
      %t7 = arith.addi %pos_1, %c4 : i64
      %t8 = layout.load %bw, @zstd_bw::@cap : !llvm.ptr -> i64
      %t9 = arith.cmpi sle, %t7, %t8 : i64
      scf.if %t9 {
        %t10 = layout.load %bw, @zstd_bw::@buf : !llvm.ptr -> !llvm.ptr
        func.call @wr32(%t10, %pos_1, %acc_1) : (!llvm.ptr, i64, i64) -> ()
      } else {
        layout.store %c1, %bw, @zstd_bw::@ovf : i64, !llvm.ptr
      }
      %t11 = arith.addi %pos_1, %c4 : i64
      layout.store %t11, %bw, @zstd_bw::@pos : i64, !llvm.ptr
      %acc_2 = arith.shrui %acc_1, %c32 : i64
      %nb_3 = arith.subi %nb_2, %c32 : i64
      scf.yield %acc_2, %nb_3 : i64, i64
    } else {
      scf.yield %acc_1, %nb_2 : i64, i64
    }
    layout.store %if_1#0, %bw, @zstd_bw::@acc : i64, !llvm.ptr
    layout.store %if_1#1, %bw, @zstd_bw::@nb : i64, !llvm.ptr
    return
  }

  // Append the end mark (a 1 bit), flush; returns the stream size, -1 on overflow.
  func.func private @bw_close(%bw: !llvm.ptr) -> i64 {
    %false = arith.constant false
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %cm1 = arith.constant -1 : i64
    %true = arith.constant true
    func.call @bw_add(%bw, %c1, %c1) : (!llvm.ptr, i64, i64) -> ()
    %acc_1 = layout.load %bw, @zstd_bw::@acc : !llvm.ptr -> i64
    %nb_1 = layout.load %bw, @zstd_bw::@nb : !llvm.ptr -> i64
    %pos_1 = layout.load %bw, @zstd_bw::@pos : !llvm.ptr -> i64
    %buf_1 = layout.load %bw, @zstd_bw::@buf : !llvm.ptr -> !llvm.ptr
    %cap_1 = layout.load %bw, @zstd_bw::@cap : !llvm.ptr -> i64
    %ovf_1 = layout.load %bw, @zstd_bw::@ovf : !llvm.ptr -> i64
    %w_1:4 = scf.while (%ovf_2 = %ovf_1, %pos_2 = %pos_1, %acc_2 = %acc_1, %nb_2 = %nb_1) : (i64, i64, i64, i64) -> (i64, i64, i64, i64) {
      %t1 = arith.cmpi sgt, %nb_2, %c0 : i64
      scf.condition(%t1) %ovf_2, %pos_2, %acc_2, %nb_2 : i64, i64, i64, i64
    } do {
    ^bb0(%ovf_3: i64, %pos_3: i64, %acc_3: i64, %nb_3: i64):
      %t2 = arith.cmpi slt, %pos_3, %cap_1 : i64
      %ovf_4 = scf.if %t2 -> (i64) {
        func.call @st8(%buf_1, %pos_3, %acc_3) : (!llvm.ptr, i64, i64) -> ()
        scf.yield %ovf_3 : i64
      } else {
        scf.yield %c1 : i64
      }
      %pos_4 = arith.addi %pos_3, %c1 : i64
      %acc_4 = arith.shrui %acc_3, %c8 : i64
      %nb_4 = arith.subi %nb_3, %c8 : i64
      scf.yield %ovf_4, %pos_4, %acc_4, %nb_4 : i64, i64, i64, i64
    }
    %t3 = arith.cmpi ne, %w_1#0, %c0 : i64
    %if_1:2 = scf.if %t3 -> (i64, i1) {
      scf.yield %cm1, %true : i64, i1
    } else {
      scf.yield %c0, %false : i64, i1
    }
    %t4 = arith.xori %if_1#1, %true : i1
    %if_2:2 = scf.if %t4 -> (i64, i1) {
      scf.yield %w_1#1, %true : i64, i1
    } else {
      scf.yield %if_1#0, %if_1#1 : i64, i1
    }
    return %if_2#0 : i64
  }

  // FSE_minTableLog.
  func.func private @fse_min_log(%total: i64, %maxsym: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %t1 = func.call @highbit(%total) : (i64) -> i64
    %t2 = arith.addi %t1, %c1 : i64
    %t3 = func.call @highbit(%maxsym) : (i64) -> i64
    %t4 = arith.addi %t3, %c2 : i64
    %t5 = arith.minsi %t2, %t4 : i64
    return %t5 : i64
  }

  // FSE_optimalTableLog_internal.
  func.func private @fse_optimal_log(%maxlog: i64, %total: i64, %maxsym: i64, %minus: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %c12 = arith.constant 12 : i64
    %t1 = arith.subi %total, %c1 : i64
    %t2 = func.call @highbit(%t1) : (i64) -> i64
    %mbs_1 = arith.subi %t2, %minus : i64
    %minb_1 = func.call @fse_min_log(%total, %maxsym) : (i64, i64) -> i64
    %t3 = arith.cmpi slt, %mbs_1, %maxlog : i64
    %tl_1 = scf.if %t3 -> (i64) {
      scf.yield %mbs_1 : i64
    } else {
      scf.yield %maxlog : i64
    }
    %t4 = arith.cmpi sgt, %minb_1, %tl_1 : i64
    %tl_2 = scf.if %t4 -> (i64) {
      scf.yield %minb_1 : i64
    } else {
      scf.yield %tl_1 : i64
    }
    %t5 = arith.maxsi %tl_2, %c5 : i64
    %t6 = arith.minsi %t5, %c12 : i64
    return %t6 : i64
  }

  // FSE_normalizeM2: secondary normalization; 0 or -1.
  func.func private @fse_normalize_m2(%norm: !llvm.ptr, %tl: i64, %count: !llvm.ptr, %total0: i64, %maxsym: i64, %lowprob: i64) -> i64 {
    %false = arith.constant false
    %c0 = arith.constant 0 : i64
    %c3 = arith.constant 3 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %cm2 = arith.constant -2 : i64
    %true = arith.constant true
    %c62 = arith.constant 62 : i64
    %cm1 = arith.constant -1 : i64
    %lowth_1 = arith.shrui %total0, %tl : i64
    %t1 = arith.muli %total0, %c3 : i64
    %t2 = arith.addi %tl, %c1 : i64
    %lowone_1 = arith.shrui %t1, %t2 : i64
    %t3 = arith.addi %maxsym, %c1 : i64
    %f_1:2 = scf.for %s_1 = %c0 to %t3 step %c1 iter_args(%distributed_1 = %c0, %total_1 = %total0) -> (i64, i64) : i64 {
      %c_1 = func.call @ld32(%count, %s_1) : (!llvm.ptr, i64) -> i64
      %t4 = arith.cmpi eq, %c_1, %c0 : i64
      %if_1:2 = scf.if %t4 -> (i64, i64) {
        func.call @st16(%norm, %s_1, %c0) : (!llvm.ptr, i64, i64) -> ()
        scf.yield %distributed_1, %total_1 : i64, i64
      } else {
        %t5 = arith.cmpi sle, %c_1, %lowth_1 : i64
        %if_2:2 = scf.if %t5 -> (i64, i64) {
          func.call @st16(%norm, %s_1, %lowprob) : (!llvm.ptr, i64, i64) -> ()
          %distributed_2 = arith.addi %distributed_1, %c1 : i64
          %total_2 = arith.subi %total_1, %c_1 : i64
          scf.yield %distributed_2, %total_2 : i64, i64
        } else {
          %t6 = arith.cmpi sle, %c_1, %lowone_1 : i64
          %if_3:2 = scf.if %t6 -> (i64, i64) {
            func.call @st16(%norm, %s_1, %c1) : (!llvm.ptr, i64, i64) -> ()
            %distributed_3 = arith.addi %distributed_1, %c1 : i64
            %total_3 = arith.subi %total_1, %c_1 : i64
            scf.yield %distributed_3, %total_3 : i64, i64
          } else {
            func.call @st16(%norm, %s_1, %cm2) : (!llvm.ptr, i64, i64) -> ()
            scf.yield %distributed_1, %total_1 : i64, i64
          }
          scf.yield %if_3#0, %if_3#1 : i64, i64
        }
        scf.yield %if_2#0, %if_2#1 : i64, i64
      }
      scf.yield %if_1#0, %if_1#1 : i64, i64
    }
    %t8 = arith.shli %c1, %tl : i64
    %todist_1 = arith.subi %t8, %f_1#0 : i64
    %t9 = arith.cmpi eq, %todist_1, %c0 : i64
    %if_4:2 = scf.if %t9 -> (i64, i1) {
      scf.yield %c0, %true : i64, i1
    } else {
      scf.yield %c0, %false : i64, i1
    }
    %t10 = arith.xori %if_4#1, %true : i1
    %if_5:6 = scf.if %t10 -> (i64, i64, i64, i64, i64, i1) {
      %t11 = arith.divui %f_1#1, %todist_1 : i64
      %t12 = arith.cmpi sgt, %t11, %lowone_1 : i64
      %if_6:4 = scf.if %t12 -> (i64, i64, i64, i64) {
        %t13 = arith.muli %f_1#1, %c3 : i64
        %t14 = arith.muli %todist_1, %c2 : i64
        %lowone_2 = arith.divui %t13, %t14 : i64
        %t15 = arith.addi %maxsym, %c1 : i64
        %f_2:2 = scf.for %s_2 = %c0 to %t15 step %c1 iter_args(%distributed_4 = %f_1#0, %total_4 = %f_1#1) -> (i64, i64) : i64 {
          %c_2 = func.call @ld32(%count, %s_2) : (!llvm.ptr, i64) -> i64
          %t16 = func.call @ld16s(%norm, %s_2) : (!llvm.ptr, i64) -> i64
          %t18 = arith.cmpi eq, %t16, %cm2 : i64
          %t19 = arith.cmpi sle, %c_2, %lowone_2 : i64
          %t20 = arith.andi %t18, %t19 : i1
          %if_7:2 = scf.if %t20 -> (i64, i64) {
            func.call @st16(%norm, %s_2, %c1) : (!llvm.ptr, i64, i64) -> ()
            %distributed_5 = arith.addi %distributed_4, %c1 : i64
            %total_5 = arith.subi %total_4, %c_2 : i64
            scf.yield %distributed_5, %total_5 : i64, i64
          } else {
            scf.yield %distributed_4, %total_4 : i64, i64
          }
          scf.yield %if_7#0, %if_7#1 : i64, i64
        }
        %t21 = arith.shli %c1, %tl : i64
        %todist_2 = arith.subi %t21, %f_2#0 : i64
        scf.yield %lowone_2, %f_2#0, %f_2#1, %todist_2 : i64, i64, i64, i64
      } else {
        scf.yield %lowone_1, %f_1#0, %f_1#1, %todist_1 : i64, i64, i64, i64
      }
      %t22 = arith.addi %maxsym, %c1 : i64
      %t23 = arith.cmpi eq, %if_6#1, %t22 : i64
      %if_8:2 = scf.if %t23 -> (i64, i1) {
        %t24 = arith.addi %maxsym, %c1 : i64
        %f_3:2 = scf.for %s_3 = %c0 to %t24 step %c1 iter_args(%maxv_1 = %c0, %maxc_1 = %c0) -> (i64, i64) : i64 {
          %c_3 = func.call @ld32(%count, %s_3) : (!llvm.ptr, i64) -> i64
          %t25 = arith.cmpi sgt, %c_3, %maxc_1 : i64
          %if_9:2 = scf.if %t25 -> (i64, i64) {
            scf.yield %s_3, %c_3 : i64, i64
          } else {
            scf.yield %maxv_1, %maxc_1 : i64, i64
          }
          scf.yield %if_9#0, %if_9#1 : i64, i64
        }
        %t26 = func.call @ld16s(%norm, %f_3#0) : (!llvm.ptr, i64) -> i64
        %t27 = arith.addi %t26, %if_6#3 : i64
        func.call @st16(%norm, %f_3#0, %t27) : (!llvm.ptr, i64, i64) -> ()
        scf.yield %c0, %true : i64, i1
      } else {
        scf.yield %if_4#0, %if_4#1 : i64, i1
      }
      %t28 = arith.xori %if_8#1, %true : i1
      %if_10:3 = scf.if %t28 -> (i64, i1, i64) {
        %t29 = arith.cmpi eq, %if_6#2, %c0 : i64
        %if_11:3 = scf.if %t29 -> (i64, i64, i1) {
          %w_1:2 = scf.while (%todist_3 = %if_6#3, %s_4 = %c0) : (i64, i64) -> (i64, i64) {
            %t30 = arith.cmpi sgt, %todist_3, %c0 : i64
            scf.condition(%t30) %todist_3, %s_4 : i64, i64
          } do {
          ^bb0(%todist_4: i64, %s_5: i64):
            %t31 = func.call @ld16s(%norm, %s_5) : (!llvm.ptr, i64) -> i64
            %t32 = arith.cmpi sgt, %t31, %c0 : i64
            %todist_5 = scf.if %t32 -> (i64) {
              %todist_6 = arith.subi %todist_4, %c1 : i64
              %t33 = func.call @ld16s(%norm, %s_5) : (!llvm.ptr, i64) -> i64
              %t34 = arith.addi %t33, %c1 : i64
              func.call @st16(%norm, %s_5, %t34) : (!llvm.ptr, i64, i64) -> ()
              scf.yield %todist_6 : i64
            } else {
              scf.yield %todist_4 : i64
            }
            %t35 = arith.addi %s_5, %c1 : i64
            %t36 = arith.addi %maxsym, %c1 : i64
            %s_6 = arith.remui %t35, %t36 : i64
            scf.yield %todist_5, %s_6 : i64, i64
          }
          scf.yield %w_1#0, %c0, %true : i64, i64, i1
        } else {
          scf.yield %if_6#3, %if_8#0, %if_8#1 : i64, i64, i1
        }
        %t37 = arith.xori %if_11#2, %true : i1
        %if_12:2 = scf.if %t37 -> (i64, i1) {
          %vsl_1 = arith.subi %c62, %tl : i64
          %t38 = arith.subi %vsl_1, %c1 : i64
          %t39 = arith.shli %c1, %t38 : i64
          %mid_1 = arith.subi %t39, %c1 : i64
          %t40 = arith.shli %c1, %vsl_1 : i64
          %t41 = arith.muli %t40, %if_11#0 : i64
          %t42 = arith.addi %t41, %mid_1 : i64
          %rstep_1 = arith.divui %t42, %if_6#2 : i64
          %lim5_1 = arith.addi %maxsym, %c1 : i64
          %w_2:4 = scf.while (%rv0_1 = %if_11#1, %ret_1 = %if_11#2, %tmp_1 = %mid_1, %s_7 = %c0) : (i64, i1, i64, i64) -> (i64, i1, i64, i64) {
            %t43 = arith.xori %ret_1, %true : i1
            %t44 = arith.cmpi slt, %s_7, %lim5_1 : i64
            %t45 = arith.andi %t43, %t44 : i1
            scf.condition(%t45) %rv0_1, %ret_1, %tmp_1, %s_7 : i64, i1, i64, i64
          } do {
          ^bb0(%rv0_2: i64, %ret_2: i1, %tmp_2: i64, %s_8: i64):
            %t46 = func.call @ld16s(%norm, %s_8) : (!llvm.ptr, i64) -> i64
            %t48 = arith.cmpi eq, %t46, %cm2 : i64
            %if_13:3 = scf.if %t48 -> (i64, i1, i64) {
              %t49 = func.call @ld32(%count, %s_8) : (!llvm.ptr, i64) -> i64
              %t50 = arith.muli %t49, %rstep_1 : i64
              %end_1 = arith.addi %tmp_2, %t50 : i64
              %sstart_1 = arith.shrui %tmp_2, %vsl_1 : i64
              %send_1 = arith.shrui %end_1, %vsl_1 : i64
              %w_3 = arith.subi %send_1, %sstart_1 : i64
              %t51 = arith.cmpi slt, %w_3, %c1 : i64
              %if_14:2 = scf.if %t51 -> (i64, i1) {
                scf.yield %cm1, %true : i64, i1
              } else {
                scf.yield %rv0_2, %ret_2 : i64, i1
              }
              %t52 = arith.xori %if_14#1, %true : i1
              %tmp_3 = scf.if %t52 -> (i64) {
                func.call @st16(%norm, %s_8, %w_3) : (!llvm.ptr, i64, i64) -> ()
                scf.yield %end_1 : i64
              } else {
                scf.yield %tmp_2 : i64
              }
              scf.yield %if_14#0, %if_14#1, %tmp_3 : i64, i1, i64
            } else {
              scf.yield %rv0_2, %ret_2, %tmp_2 : i64, i1, i64
            }
            %s_9 = arith.addi %s_8, %c1 : i64
            scf.yield %if_13#0, %if_13#1, %if_13#2, %s_9 : i64, i1, i64, i64
          }
          %t53 = arith.xori %w_2#1, %true : i1
          %if_15:2 = scf.if %t53 -> (i64, i1) {
            scf.yield %c0, %true : i64, i1
          } else {
            scf.yield %w_2#0, %w_2#1 : i64, i1
          }
          scf.yield %if_15#0, %if_15#1 : i64, i1
        } else {
          scf.yield %if_11#1, %if_11#2 : i64, i1
        }
        scf.yield %if_12#0, %if_12#1, %if_11#0 : i64, i1, i64
      } else {
        scf.yield %if_8#0, %if_8#1, %if_6#3 : i64, i1, i64
      }
      scf.yield %if_6#0, %if_10#2, %if_6#1, %if_6#2, %if_10#0, %if_10#1 : i64, i64, i64, i64, i64, i1
    } else {
      scf.yield %lowone_1, %todist_1, %f_1#0, %f_1#1, %if_4#0, %if_4#1 : i64, i64, i64, i64, i64, i1
    }
    return %if_5#4 : i64
  }

  // FSE_normalizeCount into norm (i16): counts scaled to 2^tl with the
  // low-probability -1 marker when uselow; 0 or -1.
  func.func private @fse_normalize(%norm: !llvm.ptr, %tl: i64, %count: !llvm.ptr, %total: i64, %maxsym: i64, %uselow: i64) -> i64 {
    %false = arith.constant false
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %c62 = arith.constant 62 : i64
    %c20 = arith.constant 20 : i64
    %true = arith.constant true
    %c8 = arith.constant 8 : i64
    %RTB_addr = llvm.mlir.addressof @RTB : !llvm.ptr
    %t1 = arith.cmpi ne, %uselow, %c0 : i64
    %lowprob_1 = arith.select %t1, %cm1, %c1 : i64
    %scale_1 = arith.subi %c62, %tl : i64
    %t3 = arith.shli %c1, %c62 : i64
    %step_1 = arith.divui %t3, %total : i64
    %t4 = arith.subi %scale_1, %c20 : i64
    %vstep_1 = arith.shli %c1, %t4 : i64
    %still_1 = arith.shli %c1, %tl : i64
    %lowth_1 = arith.shrui %total, %tl : i64
    %lim1_1 = arith.addi %maxsym, %c1 : i64
    %w_1:6 = scf.while (%rv0_1 = %c0, %ret_1 = %false, %still_2 = %still_1, %largestp_1 = %c0, %largest_1 = %c0, %s_1 = %c0) : (i64, i1, i64, i64, i64, i64) -> (i64, i1, i64, i64, i64, i64) {
      %t5 = arith.xori %ret_1, %true : i1
      %t6 = arith.cmpi slt, %s_1, %lim1_1 : i64
      %t7 = arith.andi %t5, %t6 : i1
      scf.condition(%t7) %rv0_1, %ret_1, %still_2, %largestp_1, %largest_1, %s_1 : i64, i1, i64, i64, i64, i64
    } do {
    ^bb0(%rv0_2: i64, %ret_2: i1, %still_3: i64, %largestp_2: i64, %largest_2: i64, %s_2: i64):
      %c_1 = func.call @ld32(%count, %s_2) : (!llvm.ptr, i64) -> i64
      %t8 = arith.cmpi eq, %c_1, %total : i64
      %if_1:2 = scf.if %t8 -> (i64, i1) {
        scf.yield %c0, %true : i64, i1
      } else {
        scf.yield %rv0_2, %ret_2 : i64, i1
      }
      %t9 = arith.xori %if_1#1, %true : i1
      %if_2:3 = scf.if %t9 -> (i64, i64, i64) {
        %t10 = arith.cmpi eq, %c_1, %c0 : i64
        %if_3:3 = scf.if %t10 -> (i64, i64, i64) {
          func.call @st16(%norm, %s_2, %c0) : (!llvm.ptr, i64, i64) -> ()
          scf.yield %still_3, %largestp_2, %largest_2 : i64, i64, i64
        } else {
          %t11 = arith.cmpi sle, %c_1, %lowth_1 : i64
          %if_4:3 = scf.if %t11 -> (i64, i64, i64) {
            func.call @st16(%norm, %s_2, %lowprob_1) : (!llvm.ptr, i64, i64) -> ()
            %still_4 = arith.subi %still_3, %c1 : i64
            scf.yield %still_4, %largestp_2, %largest_2 : i64, i64, i64
          } else {
            %t12 = arith.muli %c_1, %step_1 : i64
            %proba_1 = arith.shrui %t12, %scale_1 : i64
            %t13 = arith.cmpi slt, %proba_1, %c8 : i64
            %proba_2 = scf.if %t13 -> (i64) {
              %t14 = func.call @ld32(%RTB_addr, %proba_1) : (!llvm.ptr, i64) -> i64
              %rest_1 = arith.muli %vstep_1, %t14 : i64
              %t15 = arith.muli %c_1, %step_1 : i64
              %t16 = arith.shli %proba_1, %scale_1 : i64
              %t17 = arith.subi %t15, %t16 : i64
              %t18 = arith.cmpi sgt, %t17, %rest_1 : i64
              %t19 = arith.extui %t18 : i1 to i64
              %proba_3 = arith.addi %proba_1, %t19 : i64
              scf.yield %proba_3 : i64
            } else {
              scf.yield %proba_1 : i64
            }
            %t20 = arith.cmpi sgt, %proba_2, %largestp_2 : i64
            %if_5:2 = scf.if %t20 -> (i64, i64) {
              scf.yield %proba_2, %s_2 : i64, i64
            } else {
              scf.yield %largestp_2, %largest_2 : i64, i64
            }
            func.call @st16(%norm, %s_2, %proba_2) : (!llvm.ptr, i64, i64) -> ()
            %still_5 = arith.subi %still_3, %proba_2 : i64
            scf.yield %still_5, %if_5#0, %if_5#1 : i64, i64, i64
          }
          scf.yield %if_4#0, %if_4#1, %if_4#2 : i64, i64, i64
        }
        scf.yield %if_3#0, %if_3#1, %if_3#2 : i64, i64, i64
      } else {
        scf.yield %still_3, %largestp_2, %largest_2 : i64, i64, i64
      }
      %s_3 = arith.addi %s_2, %c1 : i64
      scf.yield %if_1#0, %if_1#1, %if_2#0, %if_2#1, %if_2#2, %s_3 : i64, i1, i64, i64, i64, i64
    }
    %t21 = arith.xori %w_1#1, %true : i1
    %if_6:2 = scf.if %t21 -> (i64, i1) {
      %t22 = arith.subi %c0, %w_1#2 : i64
      %t23 = func.call @ld16s(%norm, %w_1#4) : (!llvm.ptr, i64) -> i64
      %t24 = arith.shrui %t23, %c1 : i64
      %t25 = arith.cmpi sge, %t22, %t24 : i64
      %if_7:2 = scf.if %t25 -> (i64, i1) {
        %rv0_3 = func.call @fse_normalize_m2(%norm, %tl, %count, %total, %maxsym, %lowprob_1) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64) -> i64
        scf.yield %rv0_3, %true : i64, i1
      } else {
        scf.yield %w_1#0, %w_1#1 : i64, i1
      }
      %t26 = arith.xori %if_7#1, %true : i1
      %if_8:2 = scf.if %t26 -> (i64, i1) {
        %t27 = func.call @ld16s(%norm, %w_1#4) : (!llvm.ptr, i64) -> i64
        %t28 = arith.addi %t27, %w_1#2 : i64
        func.call @st16(%norm, %w_1#4, %t28) : (!llvm.ptr, i64, i64) -> ()
        scf.yield %c0, %true : i64, i1
      } else {
        scf.yield %if_7#0, %if_7#1 : i64, i1
      }
      scf.yield %if_8#0, %if_8#1 : i64, i1
    } else {
      scf.yield %w_1#0, %w_1#1 : i64, i1
    }
    return %if_6#0 : i64
  }

  // FSE_writeNCount (RFC 8878 4.1.1); returns bytes written or -1.
  func.func private @fse_write_ncount(%out: !llvm.ptr, %cap: i64, %norm: !llvm.ptr, %maxsym: i64, %tl: i64) -> i64 {
    %false = arith.constant false
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %c4 = arith.constant 4 : i64
    %true = arith.constant true
    %cm1 = arith.constant -1 : i64
    %c24 = arith.constant 24 : i64
    %c65535 = arith.constant 65535 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c3 = arith.constant 3 : i64
    %c7 = arith.constant 7 : i64
    %tsize_1 = arith.shli %c1, %tl : i64
    %bits_1 = arith.subi %tl, %c5 : i64
    %remaining_1 = arith.addi %tsize_1, %c1 : i64
    %nbits_1 = arith.addi %tl, %c1 : i64
    %alpha_1 = arith.addi %maxsym, %c1 : i64
    %w_1:10 = scf.while (%sym_1 = %c0, %rv0_1 = %c0, %ret_1 = %false, %bits_2 = %bits_1, %bc_1 = %c4, %op_1 = %c0, %remaining_2 = %remaining_1, %prev0_1 = %false, %nbits_2 = %nbits_1, %threshold_1 = %tsize_1) : (i64, i64, i1, i64, i64, i64, i64, i1, i64, i64) -> (i64, i64, i1, i64, i64, i64, i64, i1, i64, i64) {
      %t1 = arith.xori %ret_1, %true : i1
      %t2 = arith.cmpi slt, %sym_1, %alpha_1 : i64
      %t3 = arith.cmpi sgt, %remaining_2, %c1 : i64
      %t4 = arith.andi %t2, %t3 : i1
      %t5 = arith.andi %t1, %t4 : i1
      scf.condition(%t5) %sym_1, %rv0_1, %ret_1, %bits_2, %bc_1, %op_1, %remaining_2, %prev0_1, %nbits_2, %threshold_1 : i64, i64, i1, i64, i64, i64, i64, i1, i64, i64
    } do {
    ^bb0(%sym_2: i64, %rv0_2: i64, %ret_2: i1, %bits_3: i64, %bc_2: i64, %op_2: i64, %remaining_3: i64, %prev0_2: i1, %nbits_3: i64, %threshold_2: i64):
      %if_1:6 = scf.if %prev0_2 -> (i64, i64, i1, i64, i64, i64) {
        %sym_3 = scf.while (%sym_4 = %sym_2) : (i64) -> (i64) {
          %t6 = arith.cmpi slt, %sym_4, %alpha_1 : i64
          %t7 = scf.if %t6 -> (i1) {
            %t8 = func.call @ld16s(%norm, %sym_4) : (!llvm.ptr, i64) -> i64
            %t9 = arith.cmpi eq, %t8, %c0 : i64
            scf.yield %t9 : i1
          } else {
            scf.yield %false : i1
          }
          scf.condition(%t7) %sym_4 : i64
        } do {
        ^bb0(%sym_5: i64):
          %sym_6 = arith.addi %sym_5, %c1 : i64
          scf.yield %sym_6 : i64
        }
        %unterminated = arith.cmpi eq, %sym_3, %alpha_1 : i64
        %run = arith.subi %sym_3, %sym_2 : i64
        %groups = arith.divui %run, %c3 : i64
        %remainder = arith.remui %run, %c3 : i64
        %words = arith.divui %groups, %c8 : i64
        %tail = arith.remui %groups, %c8 : i64
        %tailbits = arith.muli %tail, %c2 : i64
        %used = arith.addi %bc_2, %tailbits : i64
        %needed = arith.addi %used, %c2 : i64
        %spill = arith.cmpi ugt, %needed, %c16 : i64
        %extra = arith.select %spill, %c2, %c0 : i64
        %bytes = arith.muli %words, %c2 : i64
        %endwords = arith.addi %op_2, %bytes : i64
        %end = arith.addi %endwords, %extra : i64
        %full = arith.cmpi sgt, %end, %cap : i64
        %bad = arith.ori %unterminated, %full : i1
        %encoded:4 = scf.if %bad -> (i64, i1, i64, i64) {
          scf.yield %cm1, %true, %bits_3, %bc_2 : i64, i1, i64, i64
        } else {
          %ones = arith.shli %c65535, %bc_2 : i64
          %pending = scf.for %off = %op_2 to %endwords step %c2 iter_args(%acc = %bits_3) -> i64 : i64 {
            %word = arith.ori %acc, %ones : i64
            %p = llvm.getelementptr %out[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %lo = arith.trunci %word : i64 to i16
            llvm.store %lo, %p {alignment = 1 : i64} : i16, !llvm.ptr
            %hi = arith.shrui %word, %c16 : i64
            scf.yield %hi : i64
          }
          %limit = arith.shli %c1, %tailbits : i64
          %mask = arith.subi %limit, %c1 : i64
          %pairs = arith.shli %mask, %bc_2 : i64
          %last = arith.shli %remainder, %used : i64
          %part = arith.ori %pending, %pairs : i64
          %bits = arith.ori %part, %last : i64
          %left:2 = scf.if %spill -> (i64, i64) {
            %p = llvm.getelementptr %out[%endwords] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %lo = arith.trunci %bits : i64 to i16
            llvm.store %lo, %p {alignment = 1 : i64} : i16, !llvm.ptr
            %hi = arith.shrui %bits, %c16 : i64
            %bc = arith.subi %needed, %c16 : i64
            scf.yield %hi, %bc : i64, i64
          } else {
            scf.yield %bits, %needed : i64, i64
          }
          scf.yield %rv0_2, %false, %left#0, %left#1 : i64, i1, i64, i64
        }
        scf.yield %sym_3, %encoded#0, %encoded#1, %encoded#2, %encoded#3, %end : i64, i64, i1, i64, i64, i64
      } else {
        scf.yield %sym_2, %rv0_2, %ret_2, %bits_3, %bc_2, %op_2 : i64, i64, i1, i64, i64, i64
      }
      %t34 = arith.xori %if_1#2, %true : i1
      %if_10:10 = scf.if %t34 -> (i64, i64, i64, i64, i1, i64, i1, i64, i64, i64) {
        %cnt_1 = func.call @ld16s(%norm, %if_1#0) : (!llvm.ptr, i64) -> i64
        %sym_7 = arith.addi %if_1#0, %c1 : i64
        %t35 = arith.muli %c2, %threshold_2 : i64
        %t36 = arith.subi %t35, %c1 : i64
        %mx_1 = arith.subi %t36, %remaining_3 : i64
        %t37 = arith.cmpi sge, %cnt_1, %c0 : i64
        %t38 = arith.subi %c0, %cnt_1 : i64
        %t39 = arith.select %t37, %cnt_1, %t38 : i64
        %remaining_4 = arith.subi %remaining_3, %t39 : i64
        %cnt_2 = arith.addi %cnt_1, %c1 : i64
        %t40 = arith.cmpi sge, %cnt_2, %threshold_2 : i64
        %cnt_3 = scf.if %t40 -> (i64) {
          %cnt_4 = arith.addi %cnt_2, %mx_1 : i64
          scf.yield %cnt_4 : i64
        } else {
          scf.yield %cnt_2 : i64
        }
        %t41 = arith.shli %cnt_3, %if_1#4 : i64
        %bits_13 = arith.addi %if_1#3, %t41 : i64
        %bc_8 = arith.addi %if_1#4, %nbits_3 : i64
        %t42 = arith.cmpi slt, %cnt_3, %mx_1 : i64
        %bc_9 = scf.if %t42 -> (i64) {
          %bc_10 = arith.subi %bc_8, %c1 : i64
          scf.yield %bc_10 : i64
        } else {
          scf.yield %bc_8 : i64
        }
        %prev0_3 = arith.cmpi eq, %cnt_3, %c1 : i64
        %t43 = arith.cmpi slt, %remaining_4, %c1 : i64
        %if_11:2 = scf.if %t43 -> (i64, i1) {
          scf.yield %cm1, %true : i64, i1
        } else {
          scf.yield %if_1#1, %if_1#2 : i64, i1
        }
        %t44 = arith.xori %if_11#1, %true : i1
        %if_12:7 = scf.if %t44 -> (i64, i64, i64, i1, i64, i64, i64) {
          %w_4:2 = scf.while (%nbits_4 = %nbits_3, %threshold_3 = %threshold_2) : (i64, i64) -> (i64, i64) {
            %t45 = arith.cmpi slt, %remaining_4, %threshold_3 : i64
            scf.condition(%t45) %nbits_4, %threshold_3 : i64, i64
          } do {
          ^bb0(%nbits_5: i64, %threshold_4: i64):
            %nbits_6 = arith.subi %nbits_5, %c1 : i64
            %threshold_5 = arith.shrui %threshold_4, %c1 : i64
            scf.yield %nbits_6, %threshold_5 : i64, i64
          }
          %t46 = arith.cmpi sgt, %bc_9, %c16 : i64
          %if_13:5 = scf.if %t46 -> (i64, i1, i64, i64, i64) {
            %t47 = arith.addi %if_1#5, %c2 : i64
            %t48 = arith.cmpi sgt, %t47, %cap : i64
            %if_14:2 = scf.if %t48 -> (i64, i1) {
              scf.yield %cm1, %true : i64, i1
            } else {
              scf.yield %if_11#0, %if_11#1 : i64, i1
            }
            %t49 = arith.xori %if_14#1, %true : i1
            %if_15:3 = scf.if %t49 -> (i64, i64, i64) {
              func.call @st8(%out, %if_1#5, %bits_13) : (!llvm.ptr, i64, i64) -> ()
              %t50 = arith.addi %if_1#5, %c1 : i64
              %t51 = arith.shrui %bits_13, %c8 : i64
              func.call @st8(%out, %t50, %t51) : (!llvm.ptr, i64, i64) -> ()
              %op_7 = arith.addi %if_1#5, %c2 : i64
              %bits_14 = arith.shrui %bits_13, %c16 : i64
              %bc_11 = arith.subi %bc_9, %c16 : i64
              scf.yield %op_7, %bits_14, %bc_11 : i64, i64, i64
            } else {
              scf.yield %if_1#5, %bits_13, %bc_9 : i64, i64, i64
            }
            scf.yield %if_14#0, %if_14#1, %if_15#0, %if_15#1, %if_15#2 : i64, i1, i64, i64, i64
          } else {
            scf.yield %if_11#0, %if_11#1, %if_1#5, %bits_13, %bc_9 : i64, i1, i64, i64, i64
          }
          scf.yield %w_4#0, %w_4#1, %if_13#0, %if_13#1, %if_13#2, %if_13#3, %if_13#4 : i64, i64, i64, i1, i64, i64, i64
        } else {
          scf.yield %nbits_3, %threshold_2, %if_11#0, %if_11#1, %if_1#5, %bits_13, %bc_9 : i64, i64, i64, i1, i64, i64, i64
        }
        scf.yield %sym_7, %remaining_4, %if_12#5, %if_12#6, %prev0_3, %if_12#2, %if_12#3, %if_12#0, %if_12#1, %if_12#4 : i64, i64, i64, i64, i1, i64, i1, i64, i64, i64
      } else {
        scf.yield %if_1#0, %remaining_3, %if_1#3, %if_1#4, %prev0_2, %if_1#1, %if_1#2, %nbits_3, %threshold_2, %if_1#5 : i64, i64, i64, i64, i1, i64, i1, i64, i64, i64
      }
      scf.yield %if_10#0, %if_10#5, %if_10#6, %if_10#2, %if_10#3, %if_10#9, %if_10#1, %if_10#4, %if_10#7, %if_10#8 : i64, i64, i1, i64, i64, i64, i64, i1, i64, i64
    }
    %t52 = arith.xori %w_1#2, %true : i1
    %if_16:2 = scf.if %t52 -> (i64, i1) {
      %t53 = arith.cmpi ne, %w_1#6, %c1 : i64
      %if_17:2 = scf.if %t53 -> (i64, i1) {
        scf.yield %cm1, %true : i64, i1
      } else {
        scf.yield %w_1#1, %w_1#2 : i64, i1
      }
      %t54 = arith.xori %if_17#1, %true : i1
      %if_18:2 = scf.if %t54 -> (i64, i1) {
        %t55 = arith.addi %w_1#5, %c2 : i64
        %t56 = arith.cmpi sgt, %t55, %cap : i64
        %if_19:2 = scf.if %t56 -> (i64, i1) {
          scf.yield %cm1, %true : i64, i1
        } else {
          scf.yield %if_17#0, %if_17#1 : i64, i1
        }
        %t57 = arith.xori %if_19#1, %true : i1
        %if_20:2 = scf.if %t57 -> (i64, i1) {
          func.call @st8(%out, %w_1#5, %w_1#3) : (!llvm.ptr, i64, i64) -> ()
          %t58 = arith.addi %w_1#5, %c1 : i64
          %t59 = arith.shrui %w_1#3, %c8 : i64
          func.call @st8(%out, %t58, %t59) : (!llvm.ptr, i64, i64) -> ()
          %t60 = arith.addi %w_1#4, %c7 : i64
          %t61 = arith.divui %t60, %c8 : i64
          %rv0_12 = arith.addi %w_1#5, %t61 : i64
          scf.yield %rv0_12, %true : i64, i1
        } else {
          scf.yield %if_19#0, %if_19#1 : i64, i1
        }
        scf.yield %if_20#0, %if_20#1 : i64, i1
      } else {
        scf.yield %if_17#0, %if_17#1 : i64, i1
      }
      scf.yield %if_18#0, %if_18#1 : i64, i1
    } else {
      scf.yield %w_1#1, %w_1#2 : i64, i1
    }
    return %if_16#0 : i64
  }

  // FSE_buildCTable: spread symbols (step 5/8 size + 3, -1 symbols at the
  // top), next-state table and per-symbol {deltaNbBits, deltaFindState}.
  func.func private @fse_build(%cc: !llvm.ptr, %ct: !llvm.ptr, %norm: !llvm.ptr, %maxsym: i64, %tl: i64) {
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c256 = arith.constant 256 : i64
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %cm1 = arith.constant -1 : i64
    %c16 = arith.constant 16 : i64
    %tsize_1 = arith.shli %c1, %tl : i64
    %tmask_1 = arith.subi %tsize_1, %c1 : i64
    %t1 = arith.shrui %tsize_1, %c1 : i64
    %t2 = arith.shrui %tsize_1, %c3 : i64
    %t3 = arith.addi %t1, %t2 : i64
    %step_1 = arith.addi %t3, %c3 : i64
    %tmp_1 = layout.load %cc, @zstd_cctx::@fsetmp : !llvm.ptr -> !llvm.ptr
    %tsym_1 = llvm.getelementptr %tmp_1[%c256] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %state_1 = layout.addr %ct, @zstd_ct::@state : !llvm.ptr
    %tt_1 = layout.addr %ct, @zstd_ct::@tt : !llvm.ptr
    layout.store %tl, %ct, @zstd_ct::@log : i64, !llvm.ptr
    %high_1 = arith.subi %tsize_1, %c1 : i64
    func.call @st16(%tmp_1, %c0, %c0) : (!llvm.ptr, i64, i64) -> ()
    %t4 = arith.addi %maxsym, %c2 : i64
    %high_2 = scf.for %u_1 = %c1 to %t4 step %c1 iter_args(%high_3 = %high_1) -> (i64) : i64 {
      %t5 = arith.subi %u_1, %c1 : i64
      %n_1 = func.call @ld16s(%norm, %t5) : (!llvm.ptr, i64) -> i64
      %t7 = arith.cmpi eq, %n_1, %cm1 : i64
      %high_4 = scf.if %t7 -> (i64) {
        %t8 = arith.subi %u_1, %c1 : i64
        %t9 = func.call @ld16(%tmp_1, %t8) : (!llvm.ptr, i64) -> i64
        %t10 = arith.addi %t9, %c1 : i64
        func.call @st16(%tmp_1, %u_1, %t10) : (!llvm.ptr, i64, i64) -> ()
        %t11 = arith.subi %u_1, %c1 : i64
        func.call @st8(%tsym_1, %high_3, %t11) : (!llvm.ptr, i64, i64) -> ()
        %high_5 = arith.subi %high_3, %c1 : i64
        scf.yield %high_5 : i64
      } else {
        %t12 = arith.subi %u_1, %c1 : i64
        %t13 = func.call @ld16(%tmp_1, %t12) : (!llvm.ptr, i64) -> i64
        %t14 = arith.addi %t13, %n_1 : i64
        func.call @st16(%tmp_1, %u_1, %t14) : (!llvm.ptr, i64, i64) -> ()
        scf.yield %high_3 : i64
      }
      scf.yield %high_4 : i64
    }
    %t15 = arith.addi %maxsym, %c1 : i64
    %t16 = arith.addi %tsize_1, %c1 : i64
    func.call @st16(%tmp_1, %t15, %t16) : (!llvm.ptr, i64, i64) -> ()
    %t17 = arith.addi %maxsym, %c1 : i64
    %pos_1 = scf.for %s_1 = %c0 to %t17 step %c1 iter_args(%pos_2 = %c0) -> (i64) : i64 {
      %n_2 = func.call @ld16s(%norm, %s_1) : (!llvm.ptr, i64) -> i64
      %pos_3 = scf.for %k_1 = %c0 to %n_2 step %c1 iter_args(%pos_4 = %pos_2) -> (i64) : i64 {
        func.call @st8(%tsym_1, %pos_4, %s_1) : (!llvm.ptr, i64, i64) -> ()
        %t18 = arith.addi %pos_4, %step_1 : i64
        %pos_5 = arith.andi %t18, %tmask_1 : i64
        %pos_6 = scf.while (%pos_7 = %pos_5) : (i64) -> (i64) {
          %t19 = arith.cmpi sgt, %pos_7, %high_2 : i64
          scf.condition(%t19) %pos_7 : i64
        } do {
        ^bb0(%pos_8: i64):
          %t20 = arith.addi %pos_8, %step_1 : i64
          %pos_9 = arith.andi %t20, %tmask_1 : i64
          scf.yield %pos_9 : i64
        }
        scf.yield %pos_6 : i64
      }
      scf.yield %pos_3 : i64
    }
    scf.for %u_2 = %c0 to %tsize_1 step %c1 : i64 {
      %s_2 = func.call @ld8(%tsym_1, %u_2) : (!llvm.ptr, i64) -> i64
      %c_1 = func.call @ld16(%tmp_1, %s_2) : (!llvm.ptr, i64) -> i64
      %t21 = arith.addi %tsize_1, %u_2 : i64
      func.call @st16(%state_1, %c_1, %t21) : (!llvm.ptr, i64, i64) -> ()
      %t22 = arith.addi %c_1, %c1 : i64
      func.call @st16(%tmp_1, %s_2, %t22) : (!llvm.ptr, i64, i64) -> ()
    }
    %t23 = arith.addi %maxsym, %c1 : i64
    %total_1 = scf.for %s_3 = %c0 to %t23 step %c1 iter_args(%total_2 = %c0) -> (i64) : i64 {
      %n_3 = func.call @ld16s(%norm, %s_3) : (!llvm.ptr, i64) -> i64
      %t24 = arith.cmpi eq, %n_3, %c0 : i64
      %total_3 = scf.if %t24 -> (i64) {
        %t25 = arith.muli %c2, %s_3 : i64
        %t26 = arith.addi %tl, %c1 : i64
        %t27 = arith.shli %t26, %c16 : i64
        %t28 = arith.subi %t27, %tsize_1 : i64
        func.call @st32(%tt_1, %t25, %t28) : (!llvm.ptr, i64, i64) -> ()
        %t29 = arith.muli %c2, %s_3 : i64
        %t30 = arith.addi %t29, %c1 : i64
        func.call @st32(%tt_1, %t30, %c0) : (!llvm.ptr, i64, i64) -> ()
        scf.yield %total_2 : i64
      } else {
        %t32 = arith.cmpi eq, %n_3, %cm1 : i64
        %t33 = arith.cmpi eq, %n_3, %c1 : i64
        %t34 = arith.ori %t32, %t33 : i1
        %total_4 = scf.if %t34 -> (i64) {
          %t35 = arith.muli %c2, %s_3 : i64
          %t36 = arith.shli %tl, %c16 : i64
          %t37 = arith.subi %t36, %tsize_1 : i64
          func.call @st32(%tt_1, %t35, %t37) : (!llvm.ptr, i64, i64) -> ()
          %t38 = arith.muli %c2, %s_3 : i64
          %t39 = arith.addi %t38, %c1 : i64
          %t40 = arith.subi %total_2, %c1 : i64
          func.call @st32(%tt_1, %t39, %t40) : (!llvm.ptr, i64, i64) -> ()
          %total_5 = arith.addi %total_2, %c1 : i64
          scf.yield %total_5 : i64
        } else {
          %t41 = arith.subi %n_3, %c1 : i64
          %t42 = func.call @highbit(%t41) : (i64) -> i64
          %mbo_1 = arith.subi %tl, %t42 : i64
          %msp_1 = arith.shli %n_3, %mbo_1 : i64
          %t43 = arith.muli %c2, %s_3 : i64
          %t44 = arith.shli %mbo_1, %c16 : i64
          %t45 = arith.subi %t44, %msp_1 : i64
          func.call @st32(%tt_1, %t43, %t45) : (!llvm.ptr, i64, i64) -> ()
          %t46 = arith.muli %c2, %s_3 : i64
          %t47 = arith.addi %t46, %c1 : i64
          %t48 = arith.subi %total_2, %n_3 : i64
          func.call @st32(%tt_1, %t47, %t48) : (!llvm.ptr, i64, i64) -> ()
          %total_6 = arith.addi %total_2, %n_3 : i64
          scf.yield %total_6 : i64
        }
        scf.yield %total_4 : i64
      }
      scf.yield %total_3 : i64
    }
    return
  }

  // FSE_buildCTable_rle: a zero-bit table for RLE_Mode.
  func.func private @fse_build_rle(%ct: !llvm.ptr, %sym: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    layout.store %c0, %ct, @zstd_ct::@log : i64, !llvm.ptr
    %state_1 = layout.addr %ct, @zstd_ct::@state : !llvm.ptr
    func.call @st16(%state_1, %c0, %c0) : (!llvm.ptr, i64, i64) -> ()
    func.call @st16(%state_1, %c1, %c0) : (!llvm.ptr, i64, i64) -> ()
    %tt_1 = layout.addr %ct, @zstd_ct::@tt : !llvm.ptr
    %t1 = arith.muli %c2, %sym : i64
    func.call @st32(%tt_1, %t1, %c0) : (!llvm.ptr, i64, i64) -> ()
    %t2 = arith.muli %c2, %sym : i64
    %t3 = arith.addi %t2, %c1 : i64
    func.call @st32(%tt_1, %t3, %c0) : (!llvm.ptr, i64, i64) -> ()
    return
  }

  // FSE_initCState2: state after the first (last-encoded) symbol.
  func.func private @fse_init(%ct: !llvm.ptr, %sym: i64) -> i64 {
    %c2 = arith.constant 2 : i64
    %c1 = arith.constant 1 : i64
    %c32768 = arith.constant 32768 : i64
    %c16 = arith.constant 16 : i64
    %tt_1 = layout.addr %ct, @zstd_ct::@tt : !llvm.ptr
    %t1 = arith.muli %c2, %sym : i64
    %dnb_1 = func.call @ld32s(%tt_1, %t1) : (!llvm.ptr, i64) -> i64
    %t2 = arith.muli %c2, %sym : i64
    %t3 = arith.addi %t2, %c1 : i64
    %dfs_1 = func.call @ld32s(%tt_1, %t3) : (!llvm.ptr, i64) -> i64
    %t4 = arith.addi %dnb_1, %c32768 : i64
    %nbo_1 = arith.shrui %t4, %c16 : i64
    %t5 = arith.shli %nbo_1, %c16 : i64
    %v_1 = arith.subi %t5, %dnb_1 : i64
    %t6 = layout.addr %ct, @zstd_ct::@state : !llvm.ptr
    %t7 = arith.shrui %v_1, %nbo_1 : i64
    %t8 = arith.addi %t7, %dfs_1 : i64
    %t9 = func.call @ld16(%t6, %t8) : (!llvm.ptr, i64) -> i64
    return %t9 : i64
  }

  // FSE_encodeSymbol.
  func.func private @fse_step(%ct: !llvm.ptr, %state: i64, %sym: i64) -> (i64, i64) {
    %c2 = arith.constant 2 : i64
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %tt_1 = layout.addr %ct, @zstd_ct::@tt : !llvm.ptr
    %t1 = arith.muli %c2, %sym : i64
    %dnb_1 = func.call @ld32s(%tt_1, %t1) : (!llvm.ptr, i64) -> i64
    %t2 = arith.muli %c2, %sym : i64
    %t3 = arith.addi %t2, %c1 : i64
    %dfs_1 = func.call @ld32s(%tt_1, %t3) : (!llvm.ptr, i64) -> i64
    %t4 = arith.addi %state, %dnb_1 : i64
    %nbo_1 = arith.shrui %t4, %c16 : i64
    %t5 = layout.addr %ct, @zstd_ct::@state : !llvm.ptr
    %t6 = arith.shrui %state, %nbo_1 : i64
    %t7 = arith.addi %t6, %dfs_1 : i64
    %t8 = func.call @ld16(%t5, %t7) : (!llvm.ptr, i64) -> i64
    return %t8, %nbo_1 : i64, i64
  }

  func.func private @fse_encode(%bw: !llvm.ptr, %ct: !llvm.ptr, %state: i64, %sym: i64) -> i64 {
    %step:2 = func.call @fse_step(%ct, %state, %sym) : (!llvm.ptr, i64, i64) -> (i64, i64)
    func.call @bw_add(%bw, %state, %step#1) : (!llvm.ptr, i64, i64) -> ()
    return %step#0 : i64
  }

  // FSE_flushCState.
  func.func private @fse_flush(%bw: !llvm.ptr, %ct: !llvm.ptr, %state: i64) {
    %t1 = layout.load %ct, @zstd_ct::@log : !llvm.ptr -> i64
    func.call @bw_add(%bw, %state, %t1) : (!llvm.ptr, i64, i64) -> ()
    return
  }

  // FSE_compress_usingCTable with two interleaved states (symbol i uses
  // state 1 when i is even); 0 when not worth it or out of room.
  func.func private @fse_compress2(%cc: !llvm.ptr, %out: !llvm.ptr, %cap: i64, %src: !llvm.ptr, %n: i64, %ct: !llvm.ptr) -> i64 {
    %false = arith.constant false
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %true = arith.constant true
    %c1_i32 = arith.constant 1 : i32
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %bw_1 = llvm.alloca %c1_i32 x !llvm.array<48 x i8> {alignment = 8 : i64} : (i32) -> !llvm.ptr
    %t1 = arith.cmpi sle, %n, %c2 : i64
    %if_1:2 = scf.if %t1 -> (i64, i1) {
      scf.yield %c0, %true : i64, i1
    } else {
      scf.yield %c0, %false : i64, i1
    }
    %t2 = arith.xori %if_1#1, %true : i1
    %if_2:2 = scf.if %t2 -> (i64, i1) {
      func.call @bw_init(%bw_1, %out, %cap) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      %t3 = arith.subi %n, %c1 : i64
      %t4 = arith.andi %t3, %c1 : i64
      %t5 = arith.cmpi eq, %t4, %c0 : i64
      %if_3:2 = scf.if %t5 -> (i64, i64) {
        %t6 = arith.subi %n, %c1 : i64
        %t7 = func.call @ld8(%src, %t6) : (!llvm.ptr, i64) -> i64
        %s1_1 = func.call @fse_init(%ct, %t7) : (!llvm.ptr, i64) -> i64
        %t8 = arith.subi %n, %c2 : i64
        %t9 = func.call @ld8(%src, %t8) : (!llvm.ptr, i64) -> i64
        %s2_1 = func.call @fse_init(%ct, %t9) : (!llvm.ptr, i64) -> i64
        scf.yield %s1_1, %s2_1 : i64, i64
      } else {
        %t10 = arith.subi %n, %c1 : i64
        %t11 = func.call @ld8(%src, %t10) : (!llvm.ptr, i64) -> i64
        %s2_2 = func.call @fse_init(%ct, %t11) : (!llvm.ptr, i64) -> i64
        %t12 = arith.subi %n, %c2 : i64
        %t13 = func.call @ld8(%src, %t12) : (!llvm.ptr, i64) -> i64
        %s1_2 = func.call @fse_init(%ct, %t13) : (!llvm.ptr, i64) -> i64
        scf.yield %s1_2, %s2_2 : i64, i64
      }
      %i_1 = arith.subi %n, %c3 : i64
      %w_1:3 = scf.while (%s1_3 = %if_3#0, %s2_3 = %if_3#1, %i_2 = %i_1) : (i64, i64, i64) -> (i64, i64, i64) {
        %t14 = arith.cmpi sge, %i_2, %c0 : i64
        scf.condition(%t14) %s1_3, %s2_3, %i_2 : i64, i64, i64
      } do {
      ^bb0(%s1_4: i64, %s2_4: i64, %i_3: i64):
        %t15 = arith.andi %i_3, %c1 : i64
        %t16 = arith.cmpi eq, %t15, %c0 : i64
        %if_4:2 = scf.if %t16 -> (i64, i64) {
          %t17 = func.call @ld8(%src, %i_3) : (!llvm.ptr, i64) -> i64
          %s1_5 = func.call @fse_encode(%bw_1, %ct, %s1_4, %t17) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
          scf.yield %s1_5, %s2_4 : i64, i64
        } else {
          %t18 = func.call @ld8(%src, %i_3) : (!llvm.ptr, i64) -> i64
          %s2_5 = func.call @fse_encode(%bw_1, %ct, %s2_4, %t18) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
          scf.yield %s1_4, %s2_5 : i64, i64
        }
        %i_4 = arith.subi %i_3, %c1 : i64
        scf.yield %if_4#0, %if_4#1, %i_4 : i64, i64, i64
      }
      func.call @fse_flush(%bw_1, %ct, %w_1#1) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      func.call @fse_flush(%bw_1, %ct, %w_1#0) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      %r_1 = func.call @bw_close(%bw_1) : (!llvm.ptr) -> i64
      %t19 = arith.cmpi slt, %r_1, %c0 : i64
      %if_5:2 = scf.if %t19 -> (i64, i1) {
        scf.yield %c0, %true : i64, i1
      } else {
        scf.yield %if_1#0, %if_1#1 : i64, i1
      }
      %t20 = arith.xori %if_5#1, %true : i1
      %if_6:2 = scf.if %t20 -> (i64, i1) {
        scf.yield %r_1, %true : i64, i1
      } else {
        scf.yield %if_5#0, %if_5#1 : i64, i1
      }
      scf.yield %if_6#0, %if_6#1 : i64, i1
    } else {
      scf.yield %if_1#0, %if_1#1 : i64, i1
    }
    return %if_2#0 : i64
  }

  // ZSTD_entropyCost: bits to code count with its own distribution.
  func.func private @entropy_cost(%count: !llvm.ptr, %maxv: i64, %total: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c256 = arith.constant 256 : i64
    %INV_LOG256_addr = llvm.mlir.addressof @INV_LOG256 : !llvm.ptr
    %c8 = arith.constant 8 : i64
    %t1 = arith.addi %maxv, %c1 : i64
    %cost_1 = scf.for %s_1 = %c0 to %t1 step %c1 iter_args(%cost_2 = %c0) -> (i64) : i64 {
      %c_1 = func.call @ld32(%count, %s_1) : (!llvm.ptr, i64) -> i64
      %t2 = arith.muli %c256, %c_1 : i64
      %nrm_1 = arith.divui %t2, %total : i64
      %t3 = arith.cmpi ne, %c_1, %c0 : i64
      %t4 = arith.cmpi eq, %nrm_1, %c0 : i64
      %t5 = arith.andi %t3, %t4 : i1
      %nrm_2 = scf.if %t5 -> (i64) {
        scf.yield %c1 : i64
      } else {
        scf.yield %nrm_1 : i64
      }
      %t6 = func.call @ld16(%INV_LOG256_addr, %nrm_2) : (!llvm.ptr, i64) -> i64
      %t7 = arith.muli %c_1, %t6 : i64
      %cost_3 = arith.addi %cost_2, %t7 : i64
      scf.yield %cost_3 : i64
    }
    %t8 = arith.shrui %cost_1, %c8 : i64
    return %t8 : i64
  }

  // ZSTD_crossEntropyCost of count under the table norm (log alog <= 8).
  func.func private @cross_entropy_cost(%norm: !llvm.ptr, %alog: i64, %count: !llvm.ptr, %maxv: i64) -> i64 {
    %c8 = arith.constant 8 : i64
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %INV_LOG256_addr = llvm.mlir.addressof @INV_LOG256 : !llvm.ptr
    %shift_1 = arith.subi %c8, %alog : i64
    %t1 = arith.addi %maxv, %c1 : i64
    %cost_1 = scf.for %s_1 = %c0 to %t1 step %c1 iter_args(%cost_2 = %c0) -> (i64) : i64 {
      %n_1 = func.call @ld16s(%norm, %s_1) : (!llvm.ptr, i64) -> i64
      %t3 = arith.cmpi ne, %n_1, %cm1 : i64
      %na_1 = arith.select %t3, %n_1, %c1 : i64
      %t4 = func.call @ld32(%count, %s_1) : (!llvm.ptr, i64) -> i64
      %t5 = arith.shli %na_1, %shift_1 : i64
      %t6 = func.call @ld16(%INV_LOG256_addr, %t5) : (!llvm.ptr, i64) -> i64
      %t7 = arith.muli %t4, %t6 : i64
      %cost_3 = arith.addi %cost_2, %t7 : i64
      scf.yield %cost_3 : i64
    }
    %t8 = arith.shrui %cost_1, %c8 : i64
    return %t8 : i64
  }

  // ZSTD_fseBitCost of count under the previous table (norm, tl); BIG_COST
  // when a present symbol has no state in it.
  func.func private @fse_bit_cost(%norm: !llvm.ptr, %tl: i64, %nmax: i64, %count: !llvm.ptr, %maxv: i64) -> i64 {
    %false = arith.constant false
    %c0 = arith.constant 0 : i64
    %BIG_COST = arith.constant 1099511627776 : i64
    %true = arith.constant true
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %c16 = arith.constant 16 : i64
    %c8 = arith.constant 8 : i64
    %c256 = arith.constant 256 : i64
    %t1 = arith.cmpi slt, %nmax, %maxv : i64
    %if_1:2 = scf.if %t1 -> (i64, i1) {
      scf.yield %BIG_COST, %true : i64, i1
    } else {
      scf.yield %c0, %false : i64, i1
    }
    %t2 = arith.xori %if_1#1, %true : i1
    %if_2:2 = scf.if %t2 -> (i64, i1) {
      %tsize_1 = arith.shli %c1, %tl : i64
      %lim1_1 = arith.addi %maxv, %c1 : i64
      %w_1:5 = scf.while (%cont1_1 = %false, %rv0_1 = %if_1#0, %ret_1 = %if_1#1, %cost_1 = %c0, %s_1 = %c0) : (i1, i64, i1, i64, i64) -> (i1, i64, i1, i64, i64) {
        %t3 = arith.xori %ret_1, %true : i1
        %t4 = arith.cmpi slt, %s_1, %lim1_1 : i64
        %t5 = arith.andi %t3, %t4 : i1
        scf.condition(%t5) %cont1_1, %rv0_1, %ret_1, %cost_1, %s_1 : i1, i64, i1, i64, i64
      } do {
      ^bb0(%cont1_2: i1, %rv0_2: i64, %ret_2: i1, %cost_2: i64, %s_2: i64):
        %c_1 = func.call @ld32(%count, %s_2) : (!llvm.ptr, i64) -> i64
        %t6 = arith.cmpi eq, %c_1, %c0 : i64
        %cont1_3 = scf.if %t6 -> (i1) {
          scf.yield %true : i1
        } else {
          scf.yield %false : i1
        }
        %t7 = arith.xori %cont1_3, %true : i1
        %if_3:3 = scf.if %t7 -> (i64, i1, i64) {
          %n_1 = func.call @ld16s(%norm, %s_2) : (!llvm.ptr, i64) -> i64
          %t8 = arith.cmpi eq, %n_1, %c0 : i64
          %if_4:2 = scf.if %t8 -> (i64, i1) {
            scf.yield %BIG_COST, %true : i64, i1
          } else {
            scf.yield %rv0_2, %ret_2 : i64, i1
          }
          %t9 = arith.xori %if_4#1, %true : i1
          %if_5:4 = scf.if %t9 -> (i64, i64, i1, i64) {
            %t11 = arith.cmpi eq, %n_1, %cm1 : i64
            %t12 = arith.cmpi eq, %n_1, %c1 : i64
            %t13 = arith.ori %t11, %t12 : i1
            %dnb_1 = scf.if %t13 -> (i64) {
              %t14 = arith.shli %tl, %c16 : i64
              %dnb_2 = arith.subi %t14, %tsize_1 : i64
              scf.yield %dnb_2 : i64
            } else {
              %t15 = arith.subi %n_1, %c1 : i64
              %t16 = func.call @highbit(%t15) : (i64) -> i64
              %mbo_1 = arith.subi %tl, %t16 : i64
              %t17 = arith.shli %mbo_1, %c16 : i64
              %t18 = arith.shli %n_1, %mbo_1 : i64
              %dnb_3 = arith.subi %t17, %t18 : i64
              scf.yield %dnb_3 : i64
            }
            %minnb_1 = arith.shrui %dnb_1, %c16 : i64
            %t19 = arith.addi %minnb_1, %c1 : i64
            %thr_1 = arith.shli %t19, %c16 : i64
            %t20 = arith.addi %dnb_1, %tsize_1 : i64
            %dft_1 = arith.subi %thr_1, %t20 : i64
            %t21 = arith.shli %dft_1, %c8 : i64
            %ndft_1 = arith.shrui %t21, %tl : i64
            %t22 = arith.addi %minnb_1, %c1 : i64
            %t23 = arith.muli %t22, %c256 : i64
            %bitcost_1 = arith.subi %t23, %ndft_1 : i64
            %t24 = arith.addi %tl, %c1 : i64
            %t25 = arith.shli %t24, %c8 : i64
            %t26 = arith.cmpi sge, %bitcost_1, %t25 : i64
            %if_6:2 = scf.if %t26 -> (i64, i1) {
              scf.yield %BIG_COST, %true : i64, i1
            } else {
              scf.yield %if_4#0, %if_4#1 : i64, i1
            }
            %t27 = arith.xori %if_6#1, %true : i1
            %cost_3 = scf.if %t27 -> (i64) {
              %t28 = arith.muli %c_1, %bitcost_1 : i64
              %cost_4 = arith.addi %cost_2, %t28 : i64
              scf.yield %cost_4 : i64
            } else {
              scf.yield %cost_2 : i64
            }
            scf.yield %dnb_1, %if_6#0, %if_6#1, %cost_3 : i64, i64, i1, i64
          } else {
            scf.yield %c0, %if_4#0, %if_4#1, %cost_2 : i64, i64, i1, i64
          }
          scf.yield %if_5#1, %if_5#2, %if_5#3 : i64, i1, i64
        } else {
          scf.yield %rv0_2, %ret_2, %cost_2 : i64, i1, i64
        }
        %s_3 = arith.addi %s_2, %c1 : i64
        scf.yield %cont1_3, %if_3#0, %if_3#1, %if_3#2, %s_3 : i1, i64, i1, i64, i64
      }
      %t29 = arith.xori %w_1#2, %true : i1
      %if_7:2 = scf.if %t29 -> (i64, i1) {
        %rv0_3 = arith.shrui %w_1#3, %c8 : i64
        scf.yield %rv0_3, %true : i64, i1
      } else {
        scf.yield %w_1#1, %w_1#2 : i64, i1
      }
      scf.yield %if_7#0, %if_7#1 : i64, i1
    } else {
      scf.yield %if_1#0, %if_1#1 : i64, i1
    }
    return %if_2#0 : i64
  }

  // ZSTD_NCountCost: bytes of the table description of a new table.
  func.func private @ncount_cost(%cc: !llvm.ptr, %count: !llvm.ptr, %maxv: i64, %nseq: i64, %maxlog: i64) -> i64 {
    %false = arith.constant false
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c2048 = arith.constant 2048 : i64
    %BIG_COST = arith.constant 1099511627776 : i64
    %true = arith.constant true
    %c512 = arith.constant 512 : i64
    %tl_1 = func.call @fse_optimal_log(%maxlog, %nseq, %maxv, %c2) : (i64, i64, i64, i64) -> i64
    %norm_1 = layout.load %cc, @zstd_cctx::@norm : !llvm.ptr -> !llvm.ptr
    %t1 = arith.cmpi sge, %nseq, %c2048 : i64
    %t2 = arith.extui %t1 : i1 to i64
    %t3 = func.call @fse_normalize(%norm_1, %tl_1, %count, %nseq, %maxv, %t2) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64) -> i64
    %t4 = arith.cmpi ne, %t3, %c0 : i64
    %if_1:2 = scf.if %t4 -> (i64, i1) {
      scf.yield %BIG_COST, %true : i64, i1
    } else {
      scf.yield %c0, %false : i64, i1
    }
    %t5 = arith.xori %if_1#1, %true : i1
    %if_2:2 = scf.if %t5 -> (i64, i1) {
      %t6 = layout.load %cc, @zstd_cctx::@fsetmp : !llvm.ptr -> !llvm.ptr
      %t7 = llvm.getelementptr %t6[%c512] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %r_1 = func.call @fse_write_ncount(%t7, %c512, %norm_1, %maxv, %tl_1) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
      %t8 = arith.cmpi slt, %r_1, %c0 : i64
      %if_3:2 = scf.if %t8 -> (i64, i1) {
        scf.yield %BIG_COST, %true : i64, i1
      } else {
        scf.yield %if_1#0, %if_1#1 : i64, i1
      }
      %t9 = arith.xori %if_3#1, %true : i1
      %if_4:2 = scf.if %t9 -> (i64, i1) {
        scf.yield %r_1, %true : i64, i1
      } else {
        scf.yield %if_3#0, %if_3#1 : i64, i1
      }
      scf.yield %if_4#0, %if_4#1 : i64, i1
    } else {
      scf.yield %if_1#0, %if_1#1 : i64, i1
    }
    return %if_2#0 : i64
  }

  // Field f (0 count, 1 parent, 2 symbol, 3 nbBits) of tree node n (n >= -1).
  func.func private @nd(%hn: !llvm.ptr, %n: i64, %f: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %t1 = arith.addi %n, %c1 : i64
    %t2 = arith.muli %t1, %c4 : i64
    %t3 = arith.addi %t2, %f : i64
    %t4 = func.call @ld32(%hn, %t3) : (!llvm.ptr, i64) -> i64
    return %t4 : i64
  }

  func.func private @nd_set(%hn: !llvm.ptr, %n: i64, %f: i64, %v: i64) {
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %t1 = arith.addi %n, %c1 : i64
    %t2 = arith.muli %t1, %c4 : i64
    %t3 = arith.addi %t2, %f : i64
    func.call @st32(%hn, %t3, %v) : (!llvm.ptr, i64, i64) -> ()
    return
  }

  // HUF_buildTree over nodes sorted by decreasing count; returns the last
  // nonzero rank.
  func.func private @huf_tree(%hn: !llvm.ptr, %maxsym: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c256 = arith.constant 256 : i64
    %c257 = arith.constant 257 : i64
    %c2 = arith.constant 2 : i64
    %c30 = arith.constant 30 : i64
    %cm1 = arith.constant -1 : i64
    %c31 = arith.constant 31 : i64
    %c3 = arith.constant 3 : i64
    %nnr_1 = scf.while (%nnr_2 = %maxsym) : (i64) -> (i64) {
      %t1 = func.call @nd(%hn, %nnr_2, %c0) : (!llvm.ptr, i64, i64) -> i64
      %t2 = arith.cmpi eq, %t1, %c0 : i64
      scf.condition(%t2) %nnr_2 : i64
    } do {
    ^bb0(%nnr_3: i64):
      %nnr_4 = arith.subi %nnr_3, %c1 : i64
      scf.yield %nnr_4 : i64
    }
    %t3 = arith.addi %c256, %nnr_1 : i64
    %root_1 = arith.subi %t3, %c1 : i64
    %t4 = func.call @nd(%hn, %nnr_1, %c0) : (!llvm.ptr, i64, i64) -> i64
    %t5 = arith.subi %nnr_1, %c1 : i64
    %t6 = func.call @nd(%hn, %t5, %c0) : (!llvm.ptr, i64, i64) -> i64
    %t7 = arith.addi %t4, %t6 : i64
    func.call @nd_set(%hn, %c256, %c0, %t7) : (!llvm.ptr, i64, i64, i64) -> ()
    func.call @nd_set(%hn, %nnr_1, %c1, %c256) : (!llvm.ptr, i64, i64, i64) -> ()
    %t8 = arith.subi %nnr_1, %c1 : i64
    func.call @nd_set(%hn, %t8, %c1, %c256) : (!llvm.ptr, i64, i64, i64) -> ()
    %lows_1 = arith.subi %nnr_1, %c2 : i64
    %t9 = arith.addi %root_1, %c1 : i64
    scf.for %n_1 = %c257 to %t9 step %c1 : i64 {
      %t10 = arith.shli %c1, %c30 : i64
      func.call @nd_set(%hn, %n_1, %c0, %t10) : (!llvm.ptr, i64, i64, i64) -> ()
    }
    %t12 = arith.shli %c1, %c31 : i64
    func.call @nd_set(%hn, %cm1, %c0, %t12) : (!llvm.ptr, i64, i64, i64) -> ()
    %w_1:3 = scf.while (%lows_2 = %lows_1, %lown_1 = %c256, %nodenb_1 = %c257) : (i64, i64, i64) -> (i64, i64, i64) {
      %t13 = arith.cmpi sle, %nodenb_1, %root_1 : i64
      scf.condition(%t13) %lows_2, %lown_1, %nodenb_1 : i64, i64, i64
    } do {
    ^bb0(%lows_3: i64, %lown_2: i64, %nodenb_2: i64):
      %t14 = func.call @nd(%hn, %lows_3, %c0) : (!llvm.ptr, i64, i64) -> i64
      %t15 = func.call @nd(%hn, %lown_2, %c0) : (!llvm.ptr, i64, i64) -> i64
      %t16 = arith.cmpi slt, %t14, %t15 : i64
      %if_1:3 = scf.if %t16 -> (i64, i64, i64) {
        %lows_4 = arith.subi %lows_3, %c1 : i64
        scf.yield %lows_3, %lows_4, %lown_2 : i64, i64, i64
      } else {
        %lown_3 = arith.addi %lown_2, %c1 : i64
        scf.yield %lown_2, %lows_3, %lown_3 : i64, i64, i64
      }
      %t17 = func.call @nd(%hn, %if_1#1, %c0) : (!llvm.ptr, i64, i64) -> i64
      %t18 = func.call @nd(%hn, %if_1#2, %c0) : (!llvm.ptr, i64, i64) -> i64
      %t19 = arith.cmpi slt, %t17, %t18 : i64
      %if_2:3 = scf.if %t19 -> (i64, i64, i64) {
        %lows_5 = arith.subi %if_1#1, %c1 : i64
        scf.yield %if_1#1, %lows_5, %if_1#2 : i64, i64, i64
      } else {
        %lown_4 = arith.addi %if_1#2, %c1 : i64
        scf.yield %if_1#2, %if_1#1, %lown_4 : i64, i64, i64
      }
      %t20 = func.call @nd(%hn, %if_1#0, %c0) : (!llvm.ptr, i64, i64) -> i64
      %t21 = func.call @nd(%hn, %if_2#0, %c0) : (!llvm.ptr, i64, i64) -> i64
      %t22 = arith.addi %t20, %t21 : i64
      func.call @nd_set(%hn, %nodenb_2, %c0, %t22) : (!llvm.ptr, i64, i64, i64) -> ()
      func.call @nd_set(%hn, %if_1#0, %c1, %nodenb_2) : (!llvm.ptr, i64, i64, i64) -> ()
      func.call @nd_set(%hn, %if_2#0, %c1, %nodenb_2) : (!llvm.ptr, i64, i64, i64) -> ()
      %nodenb_3 = arith.addi %nodenb_2, %c1 : i64
      scf.yield %if_2#1, %if_2#2, %nodenb_3 : i64, i64, i64
    }
    func.call @nd_set(%hn, %root_1, %c3, %c0) : (!llvm.ptr, i64, i64, i64) -> ()
    %n_2 = arith.subi %root_1, %c1 : i64
    %n_3 = scf.while (%n_4 = %n_2) : (i64) -> (i64) {
      %t23 = arith.cmpi sge, %n_4, %c256 : i64
      scf.condition(%t23) %n_4 : i64
    } do {
    ^bb0(%n_5: i64):
      %t24 = func.call @nd(%hn, %n_5, %c1) : (!llvm.ptr, i64, i64) -> i64
      %t25 = func.call @nd(%hn, %t24, %c3) : (!llvm.ptr, i64, i64) -> i64
      %t26 = arith.addi %t25, %c1 : i64
      func.call @nd_set(%hn, %n_5, %c3, %t26) : (!llvm.ptr, i64, i64, i64) -> ()
      %n_6 = arith.subi %n_5, %c1 : i64
      scf.yield %n_6 : i64
    }
    %t27 = arith.addi %nnr_1, %c1 : i64
    scf.for %k_1 = %c0 to %t27 step %c1 : i64 {
      %t28 = func.call @nd(%hn, %k_1, %c1) : (!llvm.ptr, i64, i64) -> i64
      %t29 = func.call @nd(%hn, %t28, %c3) : (!llvm.ptr, i64, i64) -> i64
      %t30 = arith.addi %t29, %c1 : i64
      func.call @nd_set(%hn, %k_1, %c3, %t30) : (!llvm.ptr, i64, i64, i64) -> ()
    }
    return %nnr_1 : i64
  }

  // HUF_setMaxHeight: clamp code lengths to target bits and repay the
  // Kraft excess by lengthening the cheapest shorter codes.
  func.func private @huf_max_height(%hn: !llvm.ptr, %rank: !llvm.ptr, %last: i64, %target: i64) -> i64 {
    %false = arith.constant false
    %c0 = arith.constant 0 : i64
    %c3 = arith.constant 3 : i64
    %true = arith.constant true
    %c1 = arith.constant 1 : i64
    %c14 = arith.constant 14 : i64
    %NOSYM = arith.constant 4042322160 : i64
    %c2 = arith.constant 2 : i64
    %c12 = arith.constant 12 : i64
    %largest_1 = func.call @nd(%hn, %last, %c3) : (!llvm.ptr, i64, i64) -> i64
    %t1 = arith.cmpi sle, %largest_1, %target : i64
    %if_1:2 = scf.if %t1 -> (i64, i1) {
      scf.yield %largest_1, %true : i64, i1
    } else {
      scf.yield %c0, %false : i64, i1
    }
    %t2 = arith.xori %if_1#1, %true : i1
    %if_2:2 = scf.if %t2 -> (i64, i1) {
      %t3 = arith.subi %largest_1, %target : i64
      %bcost_1 = arith.shli %c1, %t3 : i64
      %w_1:2 = scf.while (%total_1 = %c0, %n_1 = %last) : (i64, i64) -> (i64, i64) {
        %t4 = func.call @nd(%hn, %n_1, %c3) : (!llvm.ptr, i64, i64) -> i64
        %t5 = arith.cmpi sgt, %t4, %target : i64
        scf.condition(%t5) %total_1, %n_1 : i64, i64
      } do {
      ^bb0(%total_2: i64, %n_2: i64):
        %t6 = func.call @nd(%hn, %n_2, %c3) : (!llvm.ptr, i64, i64) -> i64
        %t7 = arith.subi %largest_1, %t6 : i64
        %t8 = arith.shli %c1, %t7 : i64
        %t9 = arith.subi %bcost_1, %t8 : i64
        %total_3 = arith.addi %total_2, %t9 : i64
        func.call @nd_set(%hn, %n_2, %c3, %target) : (!llvm.ptr, i64, i64, i64) -> ()
        %n_3 = arith.subi %n_2, %c1 : i64
        scf.yield %total_3, %n_3 : i64, i64
      }
      %n_4 = scf.while (%n_5 = %w_1#1) : (i64) -> (i64) {
        %t10 = func.call @nd(%hn, %n_5, %c3) : (!llvm.ptr, i64, i64) -> i64
        %t11 = arith.cmpi eq, %t10, %target : i64
        scf.condition(%t11) %n_5 : i64
      } do {
      ^bb0(%n_6: i64):
        %n_7 = arith.subi %n_6, %c1 : i64
        scf.yield %n_7 : i64
      }
      %t12 = arith.subi %largest_1, %target : i64
      %total_4 = arith.shrui %w_1#0, %t12 : i64
      scf.for %k_1 = %c0 to %c14 step %c1 : i64 {
        func.call @st32(%rank, %k_1, %NOSYM) : (!llvm.ptr, i64, i64) -> ()
      }
      %w_2:2 = scf.while (%curnb_1 = %target, %pos_1 = %n_4) : (i64, i64) -> (i64, i64) {
        %t13 = arith.cmpi sge, %pos_1, %c0 : i64
        scf.condition(%t13) %curnb_1, %pos_1 : i64, i64
      } do {
      ^bb0(%curnb_2: i64, %pos_2: i64):
        %t14 = func.call @nd(%hn, %pos_2, %c3) : (!llvm.ptr, i64, i64) -> i64
        %t15 = arith.cmpi slt, %t14, %curnb_2 : i64
        %curnb_3 = scf.if %t15 -> (i64) {
          %curnb_4 = func.call @nd(%hn, %pos_2, %c3) : (!llvm.ptr, i64, i64) -> i64
          %t16 = arith.subi %target, %curnb_4 : i64
          func.call @st32(%rank, %t16, %pos_2) : (!llvm.ptr, i64, i64) -> ()
          scf.yield %curnb_4 : i64
        } else {
          scf.yield %curnb_2 : i64
        }
        %pos_3 = arith.subi %pos_2, %c1 : i64
        scf.yield %curnb_3, %pos_3 : i64, i64
      }
      %w_3:2 = scf.while (%cont5_1 = %false, %total_5 = %total_4) : (i1, i64) -> (i1, i64) {
        %t17 = arith.xori %false, %true : i1
        %t18 = arith.cmpi sgt, %total_5, %c0 : i64
        %t19 = arith.andi %t17, %t18 : i1
        scf.condition(%t19) %cont5_1, %total_5 : i1, i64
      } do {
      ^bb0(%cont5_2: i1, %total_6: i64):
        %t20 = func.call @highbit(%total_6) : (i64) -> i64
        %nbd_1 = arith.addi %t20, %c1 : i64
        %w_4:3 = scf.while (%cont6_1 = %false, %nbd_2 = %nbd_1, %brk6_1 = %false) : (i1, i64, i1) -> (i1, i64, i1) {
          %t21 = arith.xori %brk6_1, %true : i1
          %t22 = arith.cmpi sgt, %nbd_2, %c1 : i64
          %t23 = arith.andi %t21, %t22 : i1
          scf.condition(%t23) %cont6_1, %nbd_2, %brk6_1 : i1, i64, i1
        } do {
        ^bb0(%cont6_2: i1, %nbd_3: i64, %brk6_2: i1):
          %hp_1 = func.call @ld32(%rank, %nbd_3) : (!llvm.ptr, i64) -> i64
          %t24 = arith.subi %nbd_3, %c1 : i64
          %lp_1 = func.call @ld32(%rank, %t24) : (!llvm.ptr, i64) -> i64
          %t25 = arith.cmpi eq, %hp_1, %NOSYM : i64
          %if_3:2 = scf.if %t25 -> (i64, i1) {
            %nbd_4 = arith.subi %nbd_3, %c1 : i64
            scf.yield %nbd_4, %true : i64, i1
          } else {
            scf.yield %nbd_3, %false : i64, i1
          }
          %t26 = arith.xori %if_3#1, %true : i1
          %if_4:2 = scf.if %t26 -> (i1, i64) {
            %t27 = arith.cmpi eq, %lp_1, %NOSYM : i64
            %brk6_3 = scf.if %t27 -> (i1) {
              scf.yield %true : i1
            } else {
              scf.yield %brk6_2 : i1
            }
            %t28 = arith.xori %brk6_3, %true : i1
            %if_5:2 = scf.if %t28 -> (i1, i64) {
              %t29 = func.call @nd(%hn, %hp_1, %c0) : (!llvm.ptr, i64, i64) -> i64
              %t30 = func.call @nd(%hn, %lp_1, %c0) : (!llvm.ptr, i64, i64) -> i64
              %t31 = arith.muli %c2, %t30 : i64
              %t32 = arith.cmpi sle, %t29, %t31 : i64
              %brk6_4 = scf.if %t32 -> (i1) {
                scf.yield %true : i1
              } else {
                scf.yield %brk6_3 : i1
              }
              %t33 = arith.xori %brk6_4, %true : i1
              %nbd_5 = scf.if %t33 -> (i64) {
                %nbd_6 = arith.subi %if_3#0, %c1 : i64
                scf.yield %nbd_6 : i64
              } else {
                scf.yield %if_3#0 : i64
              }
              scf.yield %brk6_4, %nbd_5 : i1, i64
            } else {
              scf.yield %brk6_3, %if_3#0 : i1, i64
            }
            scf.yield %if_5#0, %if_5#1 : i1, i64
          } else {
            scf.yield %brk6_2, %if_3#0 : i1, i64
          }
          scf.yield %if_3#1, %if_4#1, %if_4#0 : i1, i64, i1
        }
        %nbd_7 = scf.while (%nbd_8 = %w_4#1) : (i64) -> (i64) {
          %t34 = arith.cmpi sle, %nbd_8, %c12 : i64
          %t35 = scf.if %t34 -> (i1) {
            %t36 = func.call @ld32(%rank, %nbd_8) : (!llvm.ptr, i64) -> i64
            %t37 = arith.cmpi eq, %t36, %NOSYM : i64
            scf.yield %t37 : i1
          } else {
            scf.yield %false : i1
          }
          scf.condition(%t35) %nbd_8 : i64
        } do {
        ^bb0(%nbd_9: i64):
          %nbd_10 = arith.addi %nbd_9, %c1 : i64
          scf.yield %nbd_10 : i64
        }
        %t38 = arith.subi %nbd_7, %c1 : i64
        %t39 = arith.shli %c1, %t38 : i64
        %total_7 = arith.subi %total_6, %t39 : i64
        %rp_1 = func.call @ld32(%rank, %nbd_7) : (!llvm.ptr, i64) -> i64
        %t40 = func.call @nd(%hn, %rp_1, %c3) : (!llvm.ptr, i64, i64) -> i64
        %t41 = arith.addi %t40, %c1 : i64
        func.call @nd_set(%hn, %rp_1, %c3, %t41) : (!llvm.ptr, i64, i64, i64) -> ()
        %t42 = arith.subi %nbd_7, %c1 : i64
        %t43 = func.call @ld32(%rank, %t42) : (!llvm.ptr, i64) -> i64
        %t44 = arith.cmpi eq, %t43, %NOSYM : i64
        scf.if %t44 {
          %t45 = arith.subi %nbd_7, %c1 : i64
          func.call @st32(%rank, %t45, %rp_1) : (!llvm.ptr, i64, i64) -> ()
        }
        %t46 = arith.cmpi eq, %rp_1, %c0 : i64
        scf.if %t46 {
          func.call @st32(%rank, %nbd_7, %NOSYM) : (!llvm.ptr, i64, i64) -> ()
        } else {
          %t47 = arith.subi %rp_1, %c1 : i64
          func.call @st32(%rank, %nbd_7, %t47) : (!llvm.ptr, i64, i64) -> ()
          %t48 = arith.subi %rp_1, %c1 : i64
          %t49 = func.call @nd(%hn, %t48, %c3) : (!llvm.ptr, i64, i64) -> i64
          %t50 = arith.subi %target, %nbd_7 : i64
          %t51 = arith.cmpi ne, %t49, %t50 : i64
          scf.if %t51 {
            func.call @st32(%rank, %nbd_7, %NOSYM) : (!llvm.ptr, i64, i64) -> ()
          }
        }
        scf.yield %false, %total_7 : i1, i64
      }
      %w_5:2 = scf.while (%total_8 = %w_3#1, %n_8 = %n_4) : (i64, i64) -> (i64, i64) {
        %t52 = arith.cmpi slt, %total_8, %c0 : i64
        scf.condition(%t52) %total_8, %n_8 : i64, i64
      } do {
      ^bb0(%total_9: i64, %n_9: i64):
        %r1_1 = func.call @ld32(%rank, %c1) : (!llvm.ptr, i64) -> i64
        %t53 = arith.cmpi eq, %r1_1, %NOSYM : i64
        %if_6:2 = scf.if %t53 -> (i64, i64) {
          %n_10 = scf.while (%n_11 = %n_9) : (i64) -> (i64) {
            %t54 = func.call @nd(%hn, %n_11, %c3) : (!llvm.ptr, i64, i64) -> i64
            %t55 = arith.cmpi eq, %t54, %target : i64
            scf.condition(%t55) %n_11 : i64
          } do {
          ^bb0(%n_12: i64):
            %n_13 = arith.subi %n_12, %c1 : i64
            scf.yield %n_13 : i64
          }
          %t56 = arith.addi %n_10, %c1 : i64
          %t57 = arith.addi %n_10, %c1 : i64
          %t58 = func.call @nd(%hn, %t57, %c3) : (!llvm.ptr, i64, i64) -> i64
          %t59 = arith.subi %t58, %c1 : i64
          func.call @nd_set(%hn, %t56, %c3, %t59) : (!llvm.ptr, i64, i64, i64) -> ()
          %t60 = arith.addi %n_10, %c1 : i64
          func.call @st32(%rank, %c1, %t60) : (!llvm.ptr, i64, i64) -> ()
          %total_10 = arith.addi %total_9, %c1 : i64
          scf.yield %n_10, %total_10 : i64, i64
        } else {
          %t61 = arith.addi %r1_1, %c1 : i64
          %t62 = arith.addi %r1_1, %c1 : i64
          %t63 = func.call @nd(%hn, %t62, %c3) : (!llvm.ptr, i64, i64) -> i64
          %t64 = arith.subi %t63, %c1 : i64
          func.call @nd_set(%hn, %t61, %c3, %t64) : (!llvm.ptr, i64, i64, i64) -> ()
          %t65 = arith.addi %r1_1, %c1 : i64
          func.call @st32(%rank, %c1, %t65) : (!llvm.ptr, i64, i64) -> ()
          %total_11 = arith.addi %total_9, %c1 : i64
          scf.yield %n_9, %total_11 : i64, i64
        }
        scf.yield %if_6#1, %if_6#0 : i64, i64
      }
      scf.yield %target, %true : i64, i1
    } else {
      scf.yield %if_1#0, %if_1#1 : i64, i1
    }
    return %if_2#0 : i64
  }

  // HUF_buildCTable: length-limited canonical code for count[0..maxsym]
  // into bits (u8) and codes (u16); returns the longest code length.
  func.func private @huf_build(%cc: !llvm.ptr, %count: !llvm.ptr, %maxsym: i64, %maxbits: i64, %bits: !llvm.ptr, %codes: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c514 = arith.constant 514 : i64
    %c16 = arith.constant 16 : i64
    %c1 = arith.constant 1 : i64
    %false = arith.constant false
    %c4 = arith.constant 4 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c256 = arith.constant 256 : i64
    %hb_1 = layout.load %cc, @zstd_cctx::@huf : !llvm.ptr -> !llvm.ptr
    %hn_1 = layout.addr %hb_1, @zstd_huf_ws::@nodes : !llvm.ptr
    %t1 = arith.muli %c514, %c16 : i64
    %t2 = arith.trunci %c0 : i64 to i8
    %t3 = llvm.call @memset(%hn_1, %t2, %t1) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    // Nodes by decreasing count, ties by ascending symbol: one sort
    // (algo.sort; at most 256 keys, its sequential base case) over (~count & 0xffffffff) << 8 | sym (symbols < 256,
    // counts < 2^32), unpacked into the node records.
    %t4 = arith.addi %maxsym, %c1 : i64
    %c8s = arith.constant 8 : i64
    %m32 = arith.constant 4294967295 : i64
    %smask = arith.constant 255 : i64
    %keys = llvm.alloca %c256 x i64 : (i64) -> !llvm.ptr
    scf.for %s_1 = %c0 to %t4 step %c1 : i64 {
      %c_1 = func.call @ld32(%count, %s_1) : (!llvm.ptr, i64) -> i64
      %inv = arith.xori %c_1, %m32 : i64
      %inv32 = arith.andi %inv, %m32 : i64
      %hi = arith.shli %inv32, %c8s : i64
      %k_0 = arith.ori %hi, %s_1 : i64
      %kp = llvm.getelementptr %keys[%s_1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %k_0, %kp : i64, !llvm.ptr
    }
    algo.sort %keys, %t4
    scf.for %j_1 = %c0 to %t4 step %c1 : i64 {
      %kp = llvm.getelementptr %keys[%j_1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %k_0 = llvm.load %kp : !llvm.ptr -> i64
      %sym = arith.andi %k_0, %smask : i64
      %inv = arith.shrui %k_0, %c8s : i64
      %cnt = arith.xori %inv, %m32 : i64
      func.call @nd_set(%hn_1, %j_1, %c0, %cnt) : (!llvm.ptr, i64, i64, i64) -> ()
      func.call @nd_set(%hn_1, %j_1, %c1, %c0) : (!llvm.ptr, i64, i64, i64) -> ()
      func.call @nd_set(%hn_1, %j_1, %c2, %sym) : (!llvm.ptr, i64, i64, i64) -> ()
      func.call @nd_set(%hn_1, %j_1, %c3, %c0) : (!llvm.ptr, i64, i64, i64) -> ()
    }
    %nnr_1 = func.call @huf_tree(%hn_1, %maxsym) : (!llvm.ptr, i64) -> i64
    %t12 = layout.addr %hb_1, @zstd_huf_ws::@rank : !llvm.ptr
    %mx_1 = func.call @huf_max_height(%hn_1, %t12, %nnr_1, %maxbits) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %nbpr_1 = layout.addr %hb_1, @zstd_huf_ws::@nbpr : !llvm.ptr
    %valpr_1 = layout.addr %hb_1, @zstd_huf_ws::@valpr : !llvm.ptr
    scf.for %k_1 = %c0 to %c16 step %c1 : i64 {
      func.call @st16(%nbpr_1, %k_1, %c0) : (!llvm.ptr, i64, i64) -> ()
      func.call @st16(%valpr_1, %k_1, %c0) : (!llvm.ptr, i64, i64) -> ()
    }
    %t13 = arith.addi %nnr_1, %c1 : i64
    scf.for %k_2 = %c0 to %t13 step %c1 : i64 {
      %b_1 = func.call @nd(%hn_1, %k_2, %c3) : (!llvm.ptr, i64, i64) -> i64
      %t14 = func.call @ld16(%nbpr_1, %b_1) : (!llvm.ptr, i64) -> i64
      %t15 = arith.addi %t14, %c1 : i64
      func.call @st16(%nbpr_1, %b_1, %t15) : (!llvm.ptr, i64, i64) -> ()
    }
    %w_1:2 = scf.while (%mn_1 = %c0, %k_3 = %mx_1) : (i64, i64) -> (i64, i64) {
      %t16 = arith.cmpi sgt, %k_3, %c0 : i64
      scf.condition(%t16) %mn_1, %k_3 : i64, i64
    } do {
    ^bb0(%mn_2: i64, %k_4: i64):
      func.call @st16(%valpr_1, %k_4, %mn_2) : (!llvm.ptr, i64, i64) -> ()
      %t17 = func.call @ld16(%nbpr_1, %k_4) : (!llvm.ptr, i64) -> i64
      %mn_3 = arith.addi %mn_2, %t17 : i64
      %mn_4 = arith.shrui %mn_3, %c1 : i64
      %k_5 = arith.subi %k_4, %c1 : i64
      scf.yield %mn_4, %k_5 : i64, i64
    }
    scf.for %s_2 = %c0 to %c256 step %c1 : i64 {
      func.call @st8(%bits, %s_2, %c0) : (!llvm.ptr, i64, i64) -> ()
    }
    %t18 = arith.addi %maxsym, %c1 : i64
    scf.for %k_6 = %c0 to %t18 step %c1 : i64 {
      %t19 = func.call @nd(%hn_1, %k_6, %c2) : (!llvm.ptr, i64, i64) -> i64
      %t20 = func.call @nd(%hn_1, %k_6, %c3) : (!llvm.ptr, i64, i64) -> i64
      func.call @st8(%bits, %t19, %t20) : (!llvm.ptr, i64, i64) -> ()
    }
    %t21 = arith.addi %maxsym, %c1 : i64
    scf.for %s_3 = %c0 to %t21 step %c1 : i64 {
      %b_2 = func.call @ld8(%bits, %s_3) : (!llvm.ptr, i64) -> i64
      %t22 = func.call @ld16(%valpr_1, %b_2) : (!llvm.ptr, i64) -> i64
      func.call @st16(%codes, %s_3, %t22) : (!llvm.ptr, i64, i64) -> ()
      %t23 = func.call @ld16(%valpr_1, %b_2) : (!llvm.ptr, i64) -> i64
      %t24 = arith.addi %t23, %c1 : i64
      func.call @st16(%valpr_1, %b_2, %t24) : (!llvm.ptr, i64, i64) -> ()
    }
    return %mx_1 : i64
  }

  // HUF_compressWeights: FSE-compressed weights (table log <= 6); 0 when
  // not compressible, 1 for a single weight value, -1 on error.
  func.func private @huf_compress_weights(%cc: !llvm.ptr, %w: !llvm.ptr, %n: i64, %out: !llvm.ptr, %cap: i64) -> i64 {
    %false = arith.constant false
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %true = arith.constant true
    %c1024 = arith.constant 1024 : i64
    %c13 = arith.constant 13 : i64
    %c6 = arith.constant 6 : i64
    %c2 = arith.constant 2 : i64
    %cm1 = arith.constant -1 : i64
    %c3 = arith.constant 3 : i64
    %ct_size = layout.size @zstd_ct
    %t1 = arith.cmpi sle, %n, %c1 : i64
    %if_1:2 = scf.if %t1 -> (i64, i1) {
      scf.yield %c0, %true : i64, i1
    } else {
      scf.yield %c0, %false : i64, i1
    }
    %t2 = arith.xori %if_1#1, %true : i1
    %if_2:2 = scf.if %t2 -> (i64, i1) {
      %t3 = layout.load %cc, @zstd_cctx::@count : !llvm.ptr -> !llvm.ptr
      %count_1 = llvm.getelementptr %t3[%c1024] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %hist_1:2 = func.call @hist(%count_1, %c13, %w, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> (i64, i64)
      %t4 = arith.cmpi eq, %hist_1#1, %n : i64
      %if_3:2 = scf.if %t4 -> (i64, i1) {
        scf.yield %c1, %true : i64, i1
      } else {
        scf.yield %if_1#0, %if_1#1 : i64, i1
      }
      %t5 = arith.xori %if_3#1, %true : i1
      %if_4:2 = scf.if %t5 -> (i64, i1) {
        %t6 = arith.cmpi eq, %hist_1#1, %c1 : i64
        %if_5:2 = scf.if %t6 -> (i64, i1) {
          scf.yield %c0, %true : i64, i1
        } else {
          scf.yield %if_3#0, %if_3#1 : i64, i1
        }
        %t7 = arith.xori %if_5#1, %true : i1
        %if_6:2 = scf.if %t7 -> (i64, i1) {
          %tl_1 = func.call @fse_optimal_log(%c6, %n, %hist_1#0, %c2) : (i64, i64, i64, i64) -> i64
          %norm_1 = layout.load %cc, @zstd_cctx::@norm : !llvm.ptr -> !llvm.ptr
          %t8 = func.call @fse_normalize(%norm_1, %tl_1, %count_1, %n, %hist_1#0, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64) -> i64
          %t9 = arith.cmpi ne, %t8, %c0 : i64
          %if_7:2 = scf.if %t9 -> (i64, i1) {
            scf.yield %cm1, %true : i64, i1
          } else {
            scf.yield %if_5#0, %if_5#1 : i64, i1
          }
          %t10 = arith.xori %if_7#1, %true : i1
          %if_8:2 = scf.if %t10 -> (i64, i1) {
            %h_1 = func.call @fse_write_ncount(%out, %cap, %norm_1, %hist_1#0, %tl_1) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
            %t11 = arith.cmpi slt, %h_1, %c0 : i64
            %if_9:2 = scf.if %t11 -> (i64, i1) {
              scf.yield %cm1, %true : i64, i1
            } else {
              scf.yield %if_7#0, %if_7#1 : i64, i1
            }
            %t12 = arith.xori %if_9#1, %true : i1
            %if_10:2 = scf.if %t12 -> (i64, i1) {
              %t13 = layout.load %cc, @zstd_cctx::@ct : !llvm.ptr -> !llvm.ptr
              %t14 = arith.muli %c3, %ct_size : i64
              %ct_1 = llvm.getelementptr %t13[%t14] : (!llvm.ptr, i64) -> !llvm.ptr, i8
              func.call @fse_build(%cc, %ct_1, %norm_1, %hist_1#0, %tl_1) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> ()
              %t15 = llvm.getelementptr %out[%h_1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
              %t16 = arith.subi %cap, %h_1 : i64
              %c_1 = func.call @fse_compress2(%cc, %t15, %t16, %w, %n, %ct_1) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
              %t17 = arith.cmpi eq, %c_1, %c0 : i64
              %if_11:2 = scf.if %t17 -> (i64, i1) {
                scf.yield %c0, %true : i64, i1
              } else {
                scf.yield %if_9#0, %if_9#1 : i64, i1
              }
              %t18 = arith.xori %if_11#1, %true : i1
              %if_12:2 = scf.if %t18 -> (i64, i1) {
                %rv0_3 = arith.addi %h_1, %c_1 : i64
                scf.yield %rv0_3, %true : i64, i1
              } else {
                scf.yield %if_11#0, %if_11#1 : i64, i1
              }
              scf.yield %if_12#0, %if_12#1 : i64, i1
            } else {
              scf.yield %if_9#0, %if_9#1 : i64, i1
            }
            scf.yield %if_10#0, %if_10#1 : i64, i1
          } else {
            scf.yield %if_7#0, %if_7#1 : i64, i1
          }
          scf.yield %if_8#0, %if_8#1 : i64, i1
        } else {
          scf.yield %if_5#0, %if_5#1 : i64, i1
        }
        scf.yield %if_6#0, %if_6#1 : i64, i1
      } else {
        scf.yield %if_3#0, %if_3#1 : i64, i1
      }
      scf.yield %if_4#0, %if_4#1 : i64, i1
    } else {
      scf.yield %if_1#0, %if_1#1 : i64, i1
    }
    return %if_2#0 : i64
  }

  // HUF_writeCTable (RFC 8878 4.2.1): weights of symbols 0..maxsym-1,
  // FSE-compressed or direct 4-bit; bytes written or -1.
  func.func private @huf_write(%cc: !llvm.ptr, %bits: !llvm.ptr, %maxsym: i64, %huflog: i64, %out: !llvm.ptr, %cap: i64) -> i64 {
    %false = arith.constant false
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %true = arith.constant true
    %c2 = arith.constant 2 : i64
    %c128 = arith.constant 128 : i64
    %c127 = arith.constant 127 : i64
    %c4 = arith.constant 4 : i64
    %hb_1 = layout.load %cc, @zstd_cctx::@huf : !llvm.ptr -> !llvm.ptr
    %w_1 = layout.addr %hb_1, @zstd_huf_ws::@weights : !llvm.ptr
    scf.for %s_1 = %c0 to %maxsym step %c1 : i64 {
      %b_1 = func.call @ld8(%bits, %s_1) : (!llvm.ptr, i64) -> i64
      %t1 = arith.cmpi ne, %b_1, %c0 : i64
      %t2 = arith.addi %huflog, %c1 : i64
      %t3 = arith.subi %t2, %b_1 : i64
      %t4 = arith.select %t1, %t3, %c0 : i64
      func.call @st8(%w_1, %s_1, %t4) : (!llvm.ptr, i64, i64) -> ()
    }
    %t5 = arith.cmpi slt, %cap, %c1 : i64
    %if_1:2 = scf.if %t5 -> (i64, i1) {
      scf.yield %cm1, %true : i64, i1
    } else {
      scf.yield %c0, %false : i64, i1
    }
    %t6 = arith.xori %if_1#1, %true : i1
    %if_2:2 = scf.if %t6 -> (i64, i1) {
      %t7 = llvm.getelementptr %out[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %t8 = arith.subi %cap, %c1 : i64
      %h_1 = func.call @huf_compress_weights(%cc, %w_1, %maxsym, %t7, %t8) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %t9 = arith.cmpi slt, %h_1, %c0 : i64
      %if_3:2 = scf.if %t9 -> (i64, i1) {
        scf.yield %cm1, %true : i64, i1
      } else {
        scf.yield %if_1#0, %if_1#1 : i64, i1
      }
      %t10 = arith.xori %if_3#1, %true : i1
      %if_4:2 = scf.if %t10 -> (i64, i1) {
        %t11 = arith.cmpi sgt, %h_1, %c1 : i64
        %t12 = scf.if %t11 -> (i1) {
          %t13 = arith.divui %maxsym, %c2 : i64
          %t14 = arith.cmpi slt, %h_1, %t13 : i64
          scf.yield %t14 : i1
        } else {
          scf.yield %false : i1
        }
        %if_5:2 = scf.if %t12 -> (i64, i1) {
          func.call @st8(%out, %c0, %h_1) : (!llvm.ptr, i64, i64) -> ()
          %rv0_3 = arith.addi %h_1, %c1 : i64
          scf.yield %rv0_3, %true : i64, i1
        } else {
          scf.yield %if_3#0, %if_3#1 : i64, i1
        }
        %t15 = arith.xori %if_5#1, %true : i1
        %if_6:2 = scf.if %t15 -> (i64, i1) {
          %t16 = arith.cmpi sgt, %maxsym, %c128 : i64
          %if_7:2 = scf.if %t16 -> (i64, i1) {
            scf.yield %cm1, %true : i64, i1
          } else {
            scf.yield %if_5#0, %if_5#1 : i64, i1
          }
          %t17 = arith.xori %if_7#1, %true : i1
          %if_8:2 = scf.if %t17 -> (i64, i1) {
            %t18 = arith.addi %maxsym, %c1 : i64
            %t19 = arith.divui %t18, %c2 : i64
            %t20 = arith.addi %t19, %c1 : i64
            %t21 = arith.cmpi sgt, %t20, %cap : i64
            %if_9:2 = scf.if %t21 -> (i64, i1) {
              scf.yield %cm1, %true : i64, i1
            } else {
              scf.yield %if_7#0, %if_7#1 : i64, i1
            }
            %t22 = arith.xori %if_9#1, %true : i1
            %if_10:2 = scf.if %t22 -> (i64, i1) {
              %t23 = arith.addi %c127, %maxsym : i64
              func.call @st8(%out, %c0, %t23) : (!llvm.ptr, i64, i64) -> ()
              func.call @st8(%w_1, %maxsym, %c0) : (!llvm.ptr, i64, i64) -> ()
              %t24 = arith.addi %maxsym, %c1 : i64
              %t25 = arith.divui %t24, %c2 : i64
              scf.for %k_1 = %c0 to %t25 step %c1 : i64 {
                %t26 = arith.addi %k_1, %c1 : i64
                %t27 = arith.muli %c2, %k_1 : i64
                %t28 = func.call @ld8(%w_1, %t27) : (!llvm.ptr, i64) -> i64
                %t29 = arith.shli %t28, %c4 : i64
                %t30 = arith.muli %c2, %k_1 : i64
                %t31 = arith.addi %t30, %c1 : i64
                %t32 = func.call @ld8(%w_1, %t31) : (!llvm.ptr, i64) -> i64
                %t33 = arith.addi %t29, %t32 : i64
                func.call @st8(%out, %t26, %t33) : (!llvm.ptr, i64, i64) -> ()
              }
              %t34 = arith.addi %maxsym, %c1 : i64
              %t35 = arith.divui %t34, %c2 : i64
              %rv0_6 = arith.addi %t35, %c1 : i64
              scf.yield %rv0_6, %true : i64, i1
            } else {
              scf.yield %if_9#0, %if_9#1 : i64, i1
            }
            scf.yield %if_10#0, %if_10#1 : i64, i1
          } else {
            scf.yield %if_7#0, %if_7#1 : i64, i1
          }
          scf.yield %if_8#0, %if_8#1 : i64, i1
        } else {
          scf.yield %if_5#0, %if_5#1 : i64, i1
        }
        scf.yield %if_6#0, %if_6#1 : i64, i1
      } else {
        scf.yield %if_3#0, %if_3#1 : i64, i1
      }
      scf.yield %if_4#0, %if_4#1 : i64, i1
    } else {
      scf.yield %if_1#0, %if_1#1 : i64, i1
    }
    return %if_2#0 : i64
  }

  // HUF_estimateCompressedSize in bytes.
  func.func private @huf_estimate(%bits: !llvm.ptr, %count: !llvm.ptr, %maxsym: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %t1 = arith.addi %maxsym, %c1 : i64
    %nb_1 = scf.for %s_1 = %c0 to %t1 step %c1 iter_args(%nb_2 = %c0) -> (i64) : i64 {
      %t2 = func.call @ld8(%bits, %s_1) : (!llvm.ptr, i64) -> i64
      %t3 = func.call @ld32(%count, %s_1) : (!llvm.ptr, i64) -> i64
      %t4 = arith.muli %t2, %t3 : i64
      %nb_3 = arith.addi %nb_2, %t4 : i64
      scf.yield %nb_3 : i64
    }
    %t5 = arith.shrui %nb_1, %c3 : i64
    return %t5 : i64
  }

  // HUF_validateCTable: every present symbol has a code.
  func.func private @huf_valid(%bits: !llvm.ptr, %count: !llvm.ptr, %maxsym: i64) -> i1 {
    %true = arith.constant true
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %false = arith.constant false
    %t1 = arith.addi %maxsym, %c1 : i64
    %ok_1 = scf.for %s_1 = %c0 to %t1 step %c1 iter_args(%ok_2 = %true) -> (i1) : i64 {
      %t2 = func.call @ld32(%count, %s_1) : (!llvm.ptr, i64) -> i64
      %t3 = arith.cmpi ne, %t2, %c0 : i64
      %t4 = scf.if %t3 -> (i1) {
        %t5 = func.call @ld8(%bits, %s_1) : (!llvm.ptr, i64) -> i64
        %t6 = arith.cmpi eq, %t5, %c0 : i64
        scf.yield %t6 : i1
      } else {
        scf.yield %false : i1
      }
      %ok_3 = scf.if %t4 -> (i1) {
        scf.yield %false : i1
      } else {
        scf.yield %ok_2 : i1
      }
      scf.yield %ok_3 : i1
    }
    return %ok_1 : i1
  }

  func.func private @flush_word(%out: !llvm.ptr, %pos: i64, %word: i64, %nb: i64) -> (i64, i64, i64) {
    %c3 = arith.constant 3 : i64
    %c7 = arith.constant 7 : i64
    %cm8 = arith.constant -8 : i64
    func.call @wr64(%out, %pos, %word) : (!llvm.ptr, i64, i64) -> ()
    %bytes = arith.shrui %nb, %c3 : i64
    %next = arith.addi %pos, %bytes : i64
    %used = arith.andi %nb, %cm8 : i64
    %carry = arith.shrui %word, %used : i64
    %bits = arith.andi %nb, %c7 : i64
    return %next, %carry, %bits : i64, i64, i64
  }

  func.func private @end_word(%out: !llvm.ptr, %cap: i64, %pos: i64, %acc: i64, %nb: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %cm1 = arith.constant -1 : i64
    %bytes = arith.shrui %nb, %c3 : i64
    %last = arith.addi %pos, %bytes : i64
    %end = arith.addi %last, %c1 : i64
    %fits = arith.cmpi sle, %end, %cap : i64
    %size = scf.if %fits -> (i64) {
      %mark = arith.shli %c1, %nb : i64
      %word = arith.ori %acc, %mark : i64
      func.call @wr64(%out, %pos, %word) : (!llvm.ptr, i64, i64) -> ()
      scf.yield %end : i64
    } else {
      scf.yield %cm1 : i64
    }
    return %size : i64
  }

  func.func private @huf_pair(%bits: !llvm.ptr, %codes: !llvm.ptr, %src: !llvm.ptr, %i: i64) -> (i64, i64) {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %p = arith.subi %i, %c1 : i64
    %q = arith.subi %i, %c2 : i64
    %a = func.call @ld8(%src, %p) : (!llvm.ptr, i64) -> i64
    %b = func.call @ld8(%src, %q) : (!llvm.ptr, i64) -> i64
    %va = func.call @ld16(%codes, %a) : (!llvm.ptr, i64) -> i64
    %vb = func.call @ld16(%codes, %b) : (!llvm.ptr, i64) -> i64
    %na = func.call @ld8(%bits, %a) : (!llvm.ptr, i64) -> i64
    %nb = func.call @ld8(%bits, %b) : (!llvm.ptr, i64) -> i64
    %shifted = arith.shli %vb, %na : i64
    %v = arith.ori %va, %shifted : i64
    %n = arith.addi %na, %nb : i64
    return %v, %n : i64, i64
  }

  func.func private @huf_1x(%bits: !llvm.ptr, %codes: !llvm.ptr, %src: !llvm.ptr, %n: i64, %out: !llvm.ptr, %cap: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %bulk:4 = scf.while (%i = %n, %pos = %c0, %acc = %c0, %nb = %c0) : (i64, i64, i64, i64) -> (i64, i64, i64, i64) {
      %group = arith.cmpi sge, %i, %c4 : i64
      %room = arith.cmpi slt, %pos, %cap : i64
      %more = arith.andi %group, %room : i1
      scf.condition(%more) %i, %pos, %acc, %nb : i64, i64, i64, i64
    } do {
    ^bb0(%i: i64, %pos: i64, %acc: i64, %nb: i64):
      %j = arith.subi %i, %c2 : i64
      %a:2 = func.call @huf_pair(%bits, %codes, %src, %i) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
      %b:2 = func.call @huf_pair(%bits, %codes, %src, %j) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
      %top = arith.shli %b#0, %a#1 : i64
      %v = arith.ori %a#0, %top : i64
      %width = arith.addi %a#1, %b#1 : i64
      %shifted = arith.shli %v, %nb : i64
      %word = arith.ori %acc, %shifted : i64
      %total = arith.addi %nb, %width : i64
      %f:3 = func.call @flush_word(%out, %pos, %word, %total) : (!llvm.ptr, i64, i64, i64) -> (i64, i64, i64)
      %next = arith.subi %i, %c4 : i64
      scf.yield %next, %f#0, %f#1, %f#2 : i64, i64, i64, i64
    }
    %fits = arith.cmpi slt, %bulk#1, %cap : i64
    %result = scf.if %fits -> (i64) {
      %tail:2 = scf.for %j = %c0 to %bulk#0 step %c1 iter_args(%acc = %bulk#2, %nb = %bulk#3) -> (i64, i64) : i64 {
        %i = arith.subi %bulk#0, %j : i64
        %k = arith.subi %i, %c1 : i64
        %sym = func.call @ld8(%src, %k) : (!llvm.ptr, i64) -> i64
        %v = func.call @ld16(%codes, %sym) : (!llvm.ptr, i64) -> i64
        %width = func.call @ld8(%bits, %sym) : (!llvm.ptr, i64) -> i64
        %shifted = arith.shli %v, %nb : i64
        %word = arith.ori %acc, %shifted : i64
        %total = arith.addi %nb, %width : i64
        scf.yield %word, %total : i64, i64
      }
      %nbytes = func.call @end_word(%out, %cap, %bulk#1, %tail#0, %tail#1) : (!llvm.ptr, i64, i64, i64, i64) -> i64
      %size = arith.maxsi %nbytes, %c0 : i64
      scf.yield %size : i64
    } else {
      scf.yield %c0 : i64
    }
    return %result : i64
  }

  // HUF_compress4X_usingCTable: four streams of ceil(n/4) literals (the
  // last takes the rest) after a jump table of three LE16 sizes.
  func.func private @huf_4x(%bits: !llvm.ptr, %codes: !llvm.ptr, %src: !llvm.ptr, %n: i64, %out: !llvm.ptr, %cap: i64) -> i64 {
    %false = arith.constant false
    %c0 = arith.constant 0 : i64
    %c17 = arith.constant 17 : i64
    %c12 = arith.constant 12 : i64
    %true = arith.constant true
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c65535 = arith.constant 65535 : i64
    %c2 = arith.constant 2 : i64
    %c1 = arith.constant 1 : i64
    %t1 = arith.cmpi slt, %cap, %c17 : i64
    %t2 = arith.cmpi slt, %n, %c12 : i64
    %t3 = arith.ori %t1, %t2 : i1
    %if_1:2 = scf.if %t3 -> (i64, i1) {
      scf.yield %c0, %true : i64, i1
    } else {
      scf.yield %c0, %false : i64, i1
    }
    %t4 = arith.xori %if_1#1, %true : i1
    %if_2:2 = scf.if %t4 -> (i64, i1) {
      %t5 = arith.addi %n, %c3 : i64
      %seg_1 = arith.divui %t5, %c4 : i64
      %w_1:4 = scf.while (%rv0_1 = %if_1#0, %ret_1 = %if_1#1, %op_1 = %c6, %k_1 = %c0) : (i64, i1, i64, i64) -> (i64, i1, i64, i64) {
        %t6 = arith.xori %ret_1, %true : i1
        %t7 = arith.cmpi slt, %k_1, %c4 : i64
        %t8 = arith.andi %t6, %t7 : i1
        scf.condition(%t8) %rv0_1, %ret_1, %op_1, %k_1 : i64, i1, i64, i64
      } do {
      ^bb0(%rv0_2: i64, %ret_2: i1, %op_2: i64, %k_2: i64):
        %a_1 = arith.muli %k_2, %seg_1 : i64
        %t9 = arith.cmpi slt, %k_2, %c3 : i64
        %t10 = arith.muli %c3, %seg_1 : i64
        %t11 = arith.subi %n, %t10 : i64
        %ln_1 = arith.select %t9, %seg_1, %t11 : i64
        %t12 = llvm.getelementptr %src[%a_1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %t13 = llvm.getelementptr %out[%op_2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %t14 = arith.subi %cap, %op_2 : i64
        %r_1 = func.call @huf_1x(%bits, %codes, %t12, %ln_1, %t13, %t14) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
        %t15 = arith.cmpi eq, %r_1, %c0 : i64
        %t16 = arith.cmpi sgt, %r_1, %c65535 : i64
        %t17 = arith.ori %t15, %t16 : i1
        %if_3:2 = scf.if %t17 -> (i64, i1) {
          scf.yield %c0, %true : i64, i1
        } else {
          scf.yield %rv0_2, %ret_2 : i64, i1
        }
        %t18 = arith.xori %if_3#1, %true : i1
        %op_3 = scf.if %t18 -> (i64) {
          %t19 = arith.cmpi slt, %k_2, %c3 : i64
          scf.if %t19 {
            %t20 = arith.muli %c2, %k_2 : i64
            func.call @wr16(%out, %t20, %r_1) : (!llvm.ptr, i64, i64) -> ()
          }
          %op_4 = arith.addi %op_2, %r_1 : i64
          scf.yield %op_4 : i64
        } else {
          scf.yield %op_2 : i64
        }
        %k_3 = arith.addi %k_2, %c1 : i64
        scf.yield %if_3#0, %if_3#1, %op_3, %k_3 : i64, i1, i64, i64
      }
      %t21 = arith.xori %w_1#1, %true : i1
      %if_4:2 = scf.if %t21 -> (i64, i1) {
        scf.yield %w_1#2, %true : i64, i1
      } else {
        scf.yield %w_1#0, %w_1#1 : i64, i1
      }
      scf.yield %if_4#0, %if_4#1 : i64, i1
    } else {
      scf.yield %if_1#0, %if_1#1 : i64, i1
    }
    return %if_2#0 : i64
  }

  func.func private @huf_encode(%bits: !llvm.ptr, %codes: !llvm.ptr, %src: !llvm.ptr, %n: i64, %out: !llvm.ptr, %cap: i64, %single: i1) -> i64 {
    %false = arith.constant false
    %c0 = arith.constant 0 : i64
    %true = arith.constant true
    %if_1:2 = scf.if %single -> (i64, i1) {
      %rv0_1 = func.call @huf_1x(%bits, %codes, %src, %n, %out, %cap) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      scf.yield %rv0_1, %true : i64, i1
    } else {
      scf.yield %c0, %false : i64, i1
    }
    %t1 = arith.xori %if_1#1, %true : i1
    %if_2:2 = scf.if %t1 -> (i64, i1) {
      %rv0_2 = func.call @huf_4x(%bits, %codes, %src, %n, %out, %cap) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      scf.yield %rv0_2, %true : i64, i1
    } else {
      scf.yield %if_1#0, %if_1#1 : i64, i1
    }
    return %if_2#0 : i64
  }

  // HUF_optimalTableLog: FSE estimate, or for btultra and up the depth
  // from minTableLog to 11 with the smallest description + payload.
  func.func private @huf_optimal_log(%cc: !llvm.ptr, %count: !llvm.ptr, %maxsym: i64, %n: i64, %strat: i64) -> i64 {
    %false = arith.constant false
    %c0 = arith.constant 0 : i64
    %S_BTULTRA = arith.constant 8 : i64
    %c11 = arith.constant 11 : i64
    %c1 = arith.constant 1 : i64
    %true = arith.constant true
    %BIG_COST = arith.constant 1099511627776 : i64
    %H_HDRCAP = arith.constant 300 : i64
    %t1 = arith.cmpi slt, %strat, %S_BTULTRA : i64
    %if_1:2 = scf.if %t1 -> (i64, i1) {
      %rv0_1 = func.call @fse_optimal_log(%c11, %n, %maxsym, %c1) : (i64, i64, i64, i64) -> i64
      scf.yield %rv0_1, %true : i64, i1
    } else {
      scf.yield %c0, %false : i64, i1
    }
    %t2 = arith.xori %if_1#1, %true : i1
    %if_2:2 = scf.if %t2 -> (i64, i1) {
      %hb_1 = layout.load %cc, @zstd_cctx::@huf : !llvm.ptr -> !llvm.ptr
      %t3 = arith.addi %maxsym, %c1 : i64
      %card_1 = scf.for %s_1 = %c0 to %t3 step %c1 iter_args(%card_2 = %c0) -> (i64) : i64 {
        %t4 = func.call @ld32(%count, %s_1) : (!llvm.ptr, i64) -> i64
        %t5 = arith.cmpi ne, %t4, %c0 : i64
        %card_3 = scf.if %t5 -> (i64) {
          %card_4 = arith.addi %card_2, %c1 : i64
          scf.yield %card_4 : i64
        } else {
          scf.yield %card_2 : i64
        }
        scf.yield %card_3 : i64
      }
      %t6 = func.call @highbit(%card_1) : (i64) -> i64
      %minlog_1 = arith.addi %t6, %c1 : i64
      %w_1:4 = scf.while (%brk2_1 = %false, %g_1 = %minlog_1, %optsize_1 = %BIG_COST, %optlog_1 = %c11) : (i1, i64, i64, i64) -> (i1, i64, i64, i64) {
        %t7 = arith.xori %brk2_1, %true : i1
        %t8 = arith.cmpi sle, %g_1, %c11 : i64
        %t9 = arith.andi %t7, %t8 : i1
        scf.condition(%t9) %brk2_1, %g_1, %optsize_1, %optlog_1 : i1, i64, i64, i64
      } do {
      ^bb0(%brk2_2: i1, %g_2: i64, %optsize_2: i64, %optlog_2: i64):
        %t10 = layout.addr %hb_1, @zstd_huf_ws::@bits2 : !llvm.ptr
        %t11 = layout.addr %hb_1, @zstd_huf_ws::@codes2 : !llvm.ptr
        %mb_1 = func.call @huf_build(%cc, %count, %maxsym, %g_2, %t10, %t11) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
        %t12 = arith.cmpi slt, %mb_1, %g_2 : i64
        %t13 = arith.cmpi sgt, %g_2, %minlog_1 : i64
        %t14 = arith.andi %t12, %t13 : i1
        %brk2_3 = scf.if %t14 -> (i1) {
          scf.yield %true : i1
        } else {
          scf.yield %brk2_2 : i1
        }
        %t15 = arith.xori %brk2_3, %true : i1
        %if_3:4 = scf.if %t15 -> (i1, i64, i64, i64) {
          %t16 = layout.addr %hb_1, @zstd_huf_ws::@bits2 : !llvm.ptr
          %t17 = layout.addr %hb_1, @zstd_huf_ws::@hdr : !llvm.ptr
          %hs_1 = func.call @huf_write(%cc, %t16, %maxsym, %mb_1, %t17, %H_HDRCAP) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
          %t18 = arith.cmpi sge, %hs_1, %c0 : i64
          %if_4:3 = scf.if %t18 -> (i1, i64, i64) {
            %t19 = layout.addr %hb_1, @zstd_huf_ws::@bits2 : !llvm.ptr
            %t20 = func.call @huf_estimate(%t19, %count, %maxsym) : (!llvm.ptr, !llvm.ptr, i64) -> i64
            %ns_1 = arith.addi %t20, %hs_1 : i64
            %t21 = arith.addi %optsize_2, %c1 : i64
            %t22 = arith.cmpi sgt, %ns_1, %t21 : i64
            %brk2_4 = scf.if %t22 -> (i1) {
              scf.yield %true : i1
            } else {
              scf.yield %brk2_3 : i1
            }
            %t23 = arith.xori %brk2_4, %true : i1
            %if_5:2 = scf.if %t23 -> (i64, i64) {
              %t24 = arith.cmpi slt, %ns_1, %optsize_2 : i64
              %if_6:2 = scf.if %t24 -> (i64, i64) {
                scf.yield %ns_1, %g_2 : i64, i64
              } else {
                scf.yield %optsize_2, %optlog_2 : i64, i64
              }
              scf.yield %if_6#0, %if_6#1 : i64, i64
            } else {
              scf.yield %optsize_2, %optlog_2 : i64, i64
            }
            scf.yield %brk2_4, %if_5#0, %if_5#1 : i1, i64, i64
          } else {
            scf.yield %brk2_3, %optsize_2, %optlog_2 : i1, i64, i64
          }
          %t25 = arith.xori %if_4#0, %true : i1
          %g_3 = scf.if %t25 -> (i64) {
            %g_4 = arith.addi %g_2, %c1 : i64
            scf.yield %g_4 : i64
          } else {
            scf.yield %g_2 : i64
          }
          scf.yield %if_4#0, %if_4#1, %if_4#2, %g_3 : i1, i64, i64, i64
        } else {
          scf.yield %brk2_3, %optsize_2, %optlog_2, %g_2 : i1, i64, i64, i64
        }
        scf.yield %if_3#0, %if_3#3, %if_3#1, %if_3#2 : i1, i64, i64, i64
      }
      scf.yield %w_1#3, %true : i64, i1
    } else {
      scf.yield %if_1#0, %if_1#1 : i64, i1
    }
    return %if_2#0 : i64
  }

  // Raw/RLE literals section header (RFC 8878 3.1.1.3.1.1); returns its size.
  func.func private @lit_header(%out: !llvm.ptr, %kind: i64, %n: i64) -> i64 {
    %false = arith.constant false
    %c0 = arith.constant 0 : i64
    %c4095 = arith.constant 4095 : i64
    %c3 = arith.constant 3 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c12 = arith.constant 12 : i64
    %true = arith.constant true
    %c31 = arith.constant 31 : i64
    %c1 = arith.constant 1 : i64
    %t1 = arith.cmpi sgt, %n, %c4095 : i64
    %if_1:2 = scf.if %t1 -> (i64, i1) {
      %t2 = arith.shli %c3, %c2 : i64
      %t3 = arith.addi %kind, %t2 : i64
      %t4 = arith.shli %n, %c4 : i64
      %t5 = arith.addi %t3, %t4 : i64
      func.call @wr16(%out, %c0, %t5) : (!llvm.ptr, i64, i64) -> ()
      %t6 = arith.shrui %n, %c12 : i64
      func.call @st8(%out, %c2, %t6) : (!llvm.ptr, i64, i64) -> ()
      scf.yield %c3, %true : i64, i1
    } else {
      scf.yield %c0, %false : i64, i1
    }
    %t7 = arith.xori %if_1#1, %true : i1
    %if_2:2 = scf.if %t7 -> (i64, i1) {
      %t8 = arith.cmpi sgt, %n, %c31 : i64
      %if_3:2 = scf.if %t8 -> (i64, i1) {
        %t9 = arith.shli %c1, %c2 : i64
        %t10 = arith.addi %kind, %t9 : i64
        %t11 = arith.shli %n, %c4 : i64
        %t12 = arith.addi %t10, %t11 : i64
        func.call @wr16(%out, %c0, %t12) : (!llvm.ptr, i64, i64) -> ()
        scf.yield %c2, %true : i64, i1
      } else {
        scf.yield %if_1#0, %if_1#1 : i64, i1
      }
      %t13 = arith.xori %if_3#1, %true : i1
      %if_4:2 = scf.if %t13 -> (i64, i1) {
        %t14 = arith.shli %n, %c3 : i64
        %t15 = arith.addi %kind, %t14 : i64
        func.call @st8(%out, %c0, %t15) : (!llvm.ptr, i64, i64) -> ()
        scf.yield %c1, %true : i64, i1
      } else {
        scf.yield %if_3#0, %if_3#1 : i64, i1
      }
      scf.yield %if_4#0, %if_4#1 : i64, i1
    } else {
      scf.yield %if_1#0, %if_1#1 : i64, i1
    }
    return %if_2#0 : i64
  }

  // ZSTD_noCompressLiterals.
  func.func private @lit_raw(%out: !llvm.ptr, %cap: i64, %src: !llvm.ptr, %n: i64) -> i64 {
    %false = arith.constant false
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c31 = arith.constant 31 : i64
    %c4095 = arith.constant 4095 : i64
    %cm1 = arith.constant -1 : i64
    %true = arith.constant true
    %t1 = arith.cmpi sgt, %n, %c31 : i64
    %t2 = arith.extui %t1 : i1 to i64
    %t3 = arith.addi %c1, %t2 : i64
    %t4 = arith.cmpi sgt, %n, %c4095 : i64
    %t5 = arith.extui %t4 : i1 to i64
    %fl_1 = arith.addi %t3, %t5 : i64
    %t6 = arith.addi %n, %fl_1 : i64
    %t7 = arith.cmpi sgt, %t6, %cap : i64
    %if_1:2 = scf.if %t7 -> (i64, i1) {
      scf.yield %cm1, %true : i64, i1
    } else {
      scf.yield %c0, %false : i64, i1
    }
    %t8 = arith.xori %if_1#1, %true : i1
    %if_2:2 = scf.if %t8 -> (i64, i1) {
      %t9 = func.call @lit_header(%out, %c0, %n) : (!llvm.ptr, i64, i64) -> i64
      %t10 = llvm.getelementptr %out[%fl_1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %t11 = llvm.call @memcpy(%t10, %src, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %rv0_2 = arith.addi %n, %fl_1 : i64
      scf.yield %rv0_2, %true : i64, i1
    } else {
      scf.yield %if_1#0, %if_1#1 : i64, i1
    }
    return %if_2#0 : i64
  }

  // ZSTD_compressRleLiteralsBlock.
  func.func private @lit_rle(%out: !llvm.ptr, %cap: i64, %src: !llvm.ptr, %n: i64) -> i64 {
    %false = arith.constant false
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c31 = arith.constant 31 : i64
    %c4095 = arith.constant 4095 : i64
    %cm1 = arith.constant -1 : i64
    %true = arith.constant true
    %t1 = arith.cmpi sgt, %n, %c31 : i64
    %t2 = arith.extui %t1 : i1 to i64
    %t3 = arith.addi %c1, %t2 : i64
    %t4 = arith.cmpi sgt, %n, %c4095 : i64
    %t5 = arith.extui %t4 : i1 to i64
    %fl_1 = arith.addi %t3, %t5 : i64
    %t6 = arith.addi %fl_1, %c1 : i64
    %t7 = arith.cmpi sgt, %t6, %cap : i64
    %if_1:2 = scf.if %t7 -> (i64, i1) {
      scf.yield %cm1, %true : i64, i1
    } else {
      scf.yield %c0, %false : i64, i1
    }
    %t8 = arith.xori %if_1#1, %true : i1
    %if_2:2 = scf.if %t8 -> (i64, i1) {
      %t9 = func.call @lit_header(%out, %c1, %n) : (!llvm.ptr, i64, i64) -> i64
      %t10 = func.call @ld8(%src, %c0) : (!llvm.ptr, i64) -> i64
      func.call @st8(%out, %fl_1, %t10) : (!llvm.ptr, i64, i64) -> ()
      %rv0_2 = arith.addi %fl_1, %c1 : i64
      scf.yield %rv0_2, %true : i64, i1
    } else {
      scf.yield %if_1#0, %if_1#1 : i64, i1
    }
    return %if_2#0 : i64
  }

  // ZSTD_compressLiterals + HUF_compress_internal: literals section into
  // out; updates the Huffman table in es when a new one is emitted; bytes
  // written or -1 when out of room.
  func.func private @compress_literals(%cc: !llvm.ptr, %es: !llvm.ptr, %src: !llvm.ptr, %n: i64, %out: !llvm.ptr, %cap: i64) -> i64 {
    %false = arith.constant false
    %c0 = arith.constant 0 : i64
    %c3 = arith.constant 3 : i64
    %c1024 = arith.constant 1024 : i64
    %c16384 = arith.constant 16384 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %true = arith.constant true
    %c256 = arith.constant 256 : i64
    %c7 = arith.constant 7 : i64
    %c4 = arith.constant 4 : i64
    %S_LAZY = arith.constant 4 : i64
    %H_HDRCAP = arith.constant 300 : i64
    %c12 = arith.constant 12 : i64
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %c2 = arith.constant 2 : i64
    %S_BTULTRA = arith.constant 8 : i64
    %c6 = arith.constant 6 : i64
    %c14 = arith.constant 14 : i64
    %c16 = arith.constant 16 : i64
    %c18 = arith.constant 18 : i64
    %c22 = arith.constant 22 : i64
    %c10 = arith.constant 10 : i64
    %c512 = arith.constant 512 : i64
    %strat_1 = layout.load %cc, @zstd_cctx::@strat : !llvm.ptr -> i64
    %t1 = arith.cmpi sge, %n, %c1024 : i64
    %t2 = arith.extui %t1 : i1 to i64
    %t3 = arith.addi %c3, %t2 : i64
    %t4 = arith.cmpi sge, %n, %c16384 : i64
    %t5 = arith.extui %t4 : i1 to i64
    %lh_1 = arith.addi %t3, %t5 : i64
    %t6 = arith.subi %c9, %strat_1 : i64
    %t7 = arith.minsi %t6, %c3 : i64
    %t8 = arith.shli %c8, %t7 : i64
    %t9 = arith.cmpi slt, %n, %t8 : i64
    %if_1:2 = scf.if %t9 -> (i64, i1) {
      %rv0_1 = func.call @lit_raw(%out, %cap, %src, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      scf.yield %rv0_1, %true : i64, i1
    } else {
      scf.yield %c0, %false : i64, i1
    }
    %t10 = arith.xori %if_1#1, %true : i1
    %if_2:2 = scf.if %t10 -> (i64, i1) {
      %count_1 = layout.load %cc, @zstd_cctx::@count : !llvm.ptr -> !llvm.ptr
      %hist_1:2 = func.call @hist(%count_1, %c256, %src, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> (i64, i64)
      %t11 = arith.cmpi eq, %hist_1#1, %n : i64
      %if_3:2 = scf.if %t11 -> (i64, i1) {
        %rv0_2 = func.call @lit_rle(%out, %cap, %src, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
        scf.yield %rv0_2, %true : i64, i1
      } else {
        scf.yield %if_1#0, %if_1#1 : i64, i1
      }
      %t12 = arith.xori %if_3#1, %true : i1
      %if_4:2 = scf.if %t12 -> (i64, i1) {
        %t13 = arith.shrui %n, %c7 : i64
        %t14 = arith.addi %t13, %c4 : i64
        %t15 = arith.cmpi sle, %hist_1#1, %t14 : i64
        %if_5:2 = scf.if %t15 -> (i64, i1) {
          %rv0_3 = func.call @lit_raw(%out, %cap, %src, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
          scf.yield %rv0_3, %true : i64, i1
        } else {
          scf.yield %if_3#0, %if_3#1 : i64, i1
        }
        %t16 = arith.xori %if_5#1, %true : i1
        %if_6:2 = scf.if %t16 -> (i64, i1) {
          %single_1 = arith.cmpi slt, %n, %c256 : i64
          %hb_1 = layout.load %cc, @zstd_cctx::@huf : !llvm.ptr -> !llvm.ptr
          %ebits_1 = layout.addr %es, @zstd_es::@huf_bits : !llvm.ptr
          %ecodes_1 = layout.addr %es, @zstd_es::@huf_code : !llvm.ptr
          %nbits_1 = layout.addr %hb_1, @zstd_huf_ws::@bits : !llvm.ptr
          %ncodes_1 = layout.addr %hb_1, @zstd_huf_ws::@codes : !llvm.ptr
          %hdr_1 = layout.addr %hb_1, @zstd_huf_ws::@hdr : !llvm.ptr
          %t17 = layout.load %es, @zstd_es::@huf_valid : !llvm.ptr -> i64
          %t18 = arith.cmpi ne, %t17, %c0 : i64
          %t19 = scf.if %t18 -> (i1) {
            %t20 = func.call @huf_valid(%ebits_1, %count_1, %hist_1#0) : (!llvm.ptr, !llvm.ptr, i64) -> i1
            scf.yield %t20 : i1
          } else {
            scf.yield %false : i1
          }
          %t21 = arith.cmpi slt, %strat_1, %S_LAZY : i64
          %t22 = arith.andi %t19, %t21 : i1
          %t23 = arith.cmpi sle, %n, %c1024 : i64
          %t24 = arith.andi %t22, %t23 : i1
          %t25 = arith.xori %t24, %true : i1
          %if_7:4 = scf.if %t25 -> (i64, i64, i1, i1) {
            %hl_1 = func.call @huf_optimal_log(%cc, %count_1, %hist_1#0, %n, %strat_1) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
            %mb_1 = func.call @huf_build(%cc, %count_1, %hist_1#0, %hl_1, %nbits_1, %ncodes_1) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
            %hs_1 = func.call @huf_write(%cc, %nbits_1, %hist_1#0, %mb_1, %hdr_1, %H_HDRCAP) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
            %t26 = arith.cmpi slt, %hs_1, %c0 : i64
            %if_8:2 = scf.if %t26 -> (i64, i1) {
              %rv0_4 = func.call @lit_raw(%out, %cap, %src, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
              scf.yield %rv0_4, %true : i64, i1
            } else {
              scf.yield %if_5#0, %if_5#1 : i64, i1
            }
            %t27 = arith.xori %if_8#1, %true : i1
            %if_9:3 = scf.if %t27 -> (i1, i64, i1) {
              %userep_1 = scf.if %t19 -> (i1) {
                %olds_1 = func.call @huf_estimate(%ebits_1, %count_1, %hist_1#0) : (!llvm.ptr, !llvm.ptr, i64) -> i64
                %news_1 = func.call @huf_estimate(%nbits_1, %count_1, %hist_1#0) : (!llvm.ptr, !llvm.ptr, i64) -> i64
                %t28 = arith.addi %hs_1, %news_1 : i64
                %t29 = arith.cmpi sle, %olds_1, %t28 : i64
                %t30 = arith.addi %hs_1, %c12 : i64
                %t31 = arith.cmpi sge, %t30, %n : i64
                %t32 = arith.ori %t29, %t31 : i1
                %userep_2 = scf.if %t32 -> (i1) {
                  scf.yield %true : i1
                } else {
                  scf.yield %t24 : i1
                }
                scf.yield %userep_2 : i1
              } else {
                scf.yield %t24 : i1
              }
              %t33 = arith.xori %userep_1, %true : i1
              %t34 = arith.addi %hs_1, %c12 : i64
              %t35 = arith.cmpi sge, %t34, %n : i64
              %t36 = arith.andi %t33, %t35 : i1
              %if_10:2 = scf.if %t36 -> (i64, i1) {
                %rv0_5 = func.call @lit_raw(%out, %cap, %src, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
                scf.yield %rv0_5, %true : i64, i1
              } else {
                scf.yield %if_8#0, %if_8#1 : i64, i1
              }
              scf.yield %userep_1, %if_10#0, %if_10#1 : i1, i64, i1
            } else {
              scf.yield %t24, %if_8#0, %if_8#1 : i1, i64, i1
            }
            scf.yield %hs_1, %if_9#1, %if_9#2, %if_9#0 : i64, i64, i1, i1
          } else {
            scf.yield %c0, %if_5#0, %if_5#1, %t24 : i64, i64, i1, i1
          }
          %t37 = arith.xori %if_7#2, %true : i1
          %if_11:2 = scf.if %t37 -> (i64, i1) {
            %t38 = arith.addi %lh_1, %c1 : i64
            %t39 = arith.cmpi slt, %cap, %t38 : i64
            %if_12:2 = scf.if %t39 -> (i64, i1) {
              scf.yield %cm1, %true : i64, i1
            } else {
              scf.yield %if_7#1, %if_7#2 : i64, i1
            }
            %t40 = arith.xori %if_12#1, %true : i1
            %if_13:2 = scf.if %t40 -> (i64, i1) {
              %if_14:4 = scf.if %if_7#3 -> (i64, i64, i64, i1) {
                %t41 = llvm.getelementptr %out[%lh_1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
                %t42 = arith.subi %cap, %lh_1 : i64
                %clit_1 = func.call @huf_encode(%ebits_1, %ecodes_1, %src, %n, %t41, %t42, %single_1) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i1) -> i64
                scf.yield %c3, %clit_1, %if_12#0, %if_12#1 : i64, i64, i64, i1
              } else {
                %t43 = arith.addi %lh_1, %if_7#0 : i64
                %t44 = arith.cmpi sgt, %t43, %cap : i64
                %if_15:2 = scf.if %t44 -> (i64, i1) {
                  scf.yield %cm1, %true : i64, i1
                } else {
                  scf.yield %if_12#0, %if_12#1 : i64, i1
                }
                %t45 = arith.xori %if_15#1, %true : i1
                %clit_2 = scf.if %t45 -> (i64) {
                  %t46 = llvm.getelementptr %out[%lh_1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
                  %t47 = llvm.call @memcpy(%t46, %hdr_1, %if_7#0) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
                  %t48 = arith.addi %lh_1, %if_7#0 : i64
                  %t49 = llvm.getelementptr %out[%t48] : (!llvm.ptr, i64) -> !llvm.ptr, i8
                  %t50 = arith.subi %cap, %lh_1 : i64
                  %t51 = arith.subi %t50, %if_7#0 : i64
                  %c_1 = func.call @huf_encode(%nbits_1, %ncodes_1, %src, %n, %t49, %t51, %single_1) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i1) -> i64
                  %t52 = arith.cmpi sgt, %c_1, %c0 : i64
                  %t53 = arith.addi %if_7#0, %c_1 : i64
                  %clit_3 = arith.select %t52, %t53, %c0 : i64
                  scf.yield %clit_3 : i64
                } else {
                  scf.yield %c0 : i64
                }
                scf.yield %c2, %clit_2, %if_15#0, %if_15#1 : i64, i64, i64, i1
              }
              %t54 = arith.xori %if_14#3, %true : i1
              %if_16:2 = scf.if %t54 -> (i64, i1) {
                %t55 = arith.cmpi sge, %strat_1, %S_BTULTRA : i64
                %t56 = arith.subi %strat_1, %c1 : i64
                %mlog_1 = arith.select %t55, %t56, %c6 : i64
                %t57 = arith.shrui %n, %mlog_1 : i64
                %mingain_1 = arith.addi %t57, %c2 : i64
                %t58 = arith.cmpi eq, %if_14#1, %c0 : i64
                %t59 = arith.subi %n, %mingain_1 : i64
                %t60 = arith.cmpi sge, %if_14#1, %t59 : i64
                %t61 = arith.ori %t58, %t60 : i1
                %if_17:2 = scf.if %t61 -> (i64, i1) {
                  %rv0_8 = func.call @lit_raw(%out, %cap, %src, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
                  scf.yield %rv0_8, %true : i64, i1
                } else {
                  scf.yield %if_14#2, %if_14#3 : i64, i1
                }
                %t62 = arith.xori %if_17#1, %true : i1
                %if_18:2 = scf.if %t62 -> (i64, i1) {
                  %sizefmt_1 = arith.select %single_1, %c0, %c1 : i64
                  %t63 = arith.cmpi eq, %lh_1, %c3 : i64
                  scf.if %t63 {
                    %t64 = arith.shli %sizefmt_1, %c2 : i64
                    %t65 = arith.addi %if_14#0, %t64 : i64
                    %t66 = arith.shli %n, %c4 : i64
                    %t67 = arith.addi %t65, %t66 : i64
                    %t68 = arith.shli %if_14#1, %c14 : i64
                    %v_1 = arith.addi %t67, %t68 : i64
                    func.call @wr16(%out, %c0, %v_1) : (!llvm.ptr, i64, i64) -> ()
                    %t69 = arith.shrui %v_1, %c16 : i64
                    func.call @st8(%out, %c2, %t69) : (!llvm.ptr, i64, i64) -> ()
                  } else {
                    %t70 = arith.cmpi eq, %lh_1, %c4 : i64
                    scf.if %t70 {
                      %t71 = arith.shli %c2, %c2 : i64
                      %t72 = arith.addi %if_14#0, %t71 : i64
                      %t73 = arith.shli %n, %c4 : i64
                      %t74 = arith.addi %t72, %t73 : i64
                      %t75 = arith.shli %if_14#1, %c18 : i64
                      %t76 = arith.addi %t74, %t75 : i64
                      func.call @wr32(%out, %c0, %t76) : (!llvm.ptr, i64, i64) -> ()
                    } else {
                      %t77 = arith.shli %c3, %c2 : i64
                      %t78 = arith.addi %if_14#0, %t77 : i64
                      %t79 = arith.shli %n, %c4 : i64
                      %t80 = arith.addi %t78, %t79 : i64
                      %t81 = arith.shli %if_14#1, %c22 : i64
                      %t82 = arith.addi %t80, %t81 : i64
                      func.call @wr32(%out, %c0, %t82) : (!llvm.ptr, i64, i64) -> ()
                      %t83 = arith.shrui %if_14#1, %c10 : i64
                      func.call @st8(%out, %c4, %t83) : (!llvm.ptr, i64, i64) -> ()
                    }
                  }
                  %t84 = arith.cmpi eq, %if_14#0, %c2 : i64
                  scf.if %t84 {
                    %t85 = llvm.call @memcpy(%ebits_1, %nbits_1, %c256) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
                    %t86 = llvm.call @memcpy(%ecodes_1, %ncodes_1, %c512) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
                    layout.store %c1, %es, @zstd_es::@huf_valid : i64, !llvm.ptr
                  }
                  %rv0_9 = arith.addi %lh_1, %if_14#1 : i64
                  scf.yield %rv0_9, %true : i64, i1
                } else {
                  scf.yield %if_17#0, %if_17#1 : i64, i1
                }
                scf.yield %if_18#0, %if_18#1 : i64, i1
              } else {
                scf.yield %if_14#2, %if_14#3 : i64, i1
              }
              scf.yield %if_16#0, %if_16#1 : i64, i1
            } else {
              scf.yield %if_12#0, %if_12#1 : i64, i1
            }
            scf.yield %if_13#0, %if_13#1 : i64, i1
          } else {
            scf.yield %if_7#1, %if_7#2 : i64, i1
          }
          scf.yield %if_11#0, %if_11#1 : i64, i1
        } else {
          scf.yield %if_5#0, %if_5#1 : i64, i1
        }
        scf.yield %if_6#0, %if_6#1 : i64, i1
      } else {
        scf.yield %if_3#0, %if_3#1 : i64, i1
      }
      scf.yield %if_4#0, %if_4#1 : i64, i1
    } else {
      scf.yield %if_1#0, %if_1#1 : i64, i1
    }
    return %if_2#0 : i64
  }

  // Offset_Value of a match at distance dist after ll literals against the
  // repeat history rep[0..2] (RFC 8878 3.1.1.5), updating the history as the
  // decoder does.
  func.func private @offval(%r0: i64, %r1: i64, %r2: i64, %ll: i64, %dist: i64) -> (i64, i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %nonzero = arith.cmpi ne, %ll, %c0 : i64
    %a = arith.cmpi eq, %dist, %r0 : i64
    %b = arith.cmpi eq, %dist, %r1 : i64
    %c = arith.cmpi eq, %dist, %r2 : i64
    %minus = arith.subi %r0, %c1 : i64
    %d = arith.cmpi eq, %dist, %minus : i64
    %keep = arith.andi %a, %nonzero : i1
    %reuse = arith.ori %keep, %b : i1
    %nr1 = arith.select %keep, %r1, %r0 : i64
    %nr2 = arith.select %reuse, %r2, %r1 : i64
    %raw = arith.addi %dist, %c3 : i64
    %dec = arith.select %d, %c3, %raw : i64
    %v0 = arith.select %nonzero, %raw, %dec : i64
    %code2 = arith.select %nonzero, %c3, %c2 : i64
    %code1 = arith.select %nonzero, %c2, %c1 : i64
    %v1 = arith.select %c, %code2, %v0 : i64
    %v2 = arith.select %b, %code1, %v1 : i64
    %ov = arith.select %keep, %c1, %v2 : i64
    return %ov, %nr1, %nr2 : i64, i64, i64
  }

  // (default norm, default log, largest code, max table log) of stream st
  // (0 literal lengths, 1 offsets, 2 match lengths).
  func.func private @stream_def(%st: i64) -> (!llvm.ptr, i64, i64, i64) {
    %false = arith.constant false
    %null = llvm.mlir.zero : !llvm.ptr
    %c0 = arith.constant 0 : i64
    %LL_DEFNORM_addr = llvm.mlir.addressof @LL_DEFNORM : !llvm.ptr
    %c6 = arith.constant 6 : i64
    %c35 = arith.constant 35 : i64
    %c9 = arith.constant 9 : i64
    %true = arith.constant true
    %c1 = arith.constant 1 : i64
    %OF_DEFNORM_addr = llvm.mlir.addressof @OF_DEFNORM : !llvm.ptr
    %c5 = arith.constant 5 : i64
    %c28 = arith.constant 28 : i64
    %c8 = arith.constant 8 : i64
    %ML_DEFNORM_addr = llvm.mlir.addressof @ML_DEFNORM : !llvm.ptr
    %c52 = arith.constant 52 : i64
    %t1 = arith.cmpi eq, %st, %c0 : i64
    %if_1:5 = scf.if %t1 -> (!llvm.ptr, i64, i64, i64, i1) {
      scf.yield %LL_DEFNORM_addr, %c6, %c35, %c9, %true : !llvm.ptr, i64, i64, i64, i1
    } else {
      scf.yield %null, %c0, %c0, %c0, %false : !llvm.ptr, i64, i64, i64, i1
    }
    %t2 = arith.xori %if_1#4, %true : i1
    %if_2:5 = scf.if %t2 -> (!llvm.ptr, i64, i64, i64, i1) {
      %t3 = arith.cmpi eq, %st, %c1 : i64
      %if_3:5 = scf.if %t3 -> (!llvm.ptr, i64, i64, i64, i1) {
        scf.yield %OF_DEFNORM_addr, %c5, %c28, %c8, %true : !llvm.ptr, i64, i64, i64, i1
      } else {
        scf.yield %if_1#0, %if_1#1, %if_1#2, %if_1#3, %if_1#4 : !llvm.ptr, i64, i64, i64, i1
      }
      %t4 = arith.xori %if_3#4, %true : i1
      %if_4:5 = scf.if %t4 -> (!llvm.ptr, i64, i64, i64, i1) {
        scf.yield %ML_DEFNORM_addr, %c6, %c52, %c9, %true : !llvm.ptr, i64, i64, i64, i1
      } else {
        scf.yield %if_3#0, %if_3#1, %if_3#2, %if_3#3, %if_3#4 : !llvm.ptr, i64, i64, i64, i1
      }
      scf.yield %if_4#0, %if_4#1, %if_4#2, %if_4#3, %if_4#4 : !llvm.ptr, i64, i64, i64, i1
    } else {
      scf.yield %if_1#0, %if_1#1, %if_1#2, %if_1#3, %if_1#4 : !llvm.ptr, i64, i64, i64, i1
    }
    return %if_2#0, %if_2#1, %if_2#2, %if_2#3 : !llvm.ptr, i64, i64, i64
  }

  // ZSTD_selectEncodingType for stream st.
  func.func private @select_mode(%cc: !llvm.ptr, %es: !llvm.ptr, %st: i64, %count: !llvm.ptr, %maxv: i64, %mostfreq: i64, %nseq: i64) -> i64 {
    %false = arith.constant false
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %M_BASIC = arith.constant 0 : i64
    %true = arith.constant true
    %M_RLE = arith.constant 1 : i64
    %S_LAZY = arith.constant 4 : i64
    %c10 = arith.constant 10 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %M_COMPRESSED = arith.constant 2 : i64
    %BIG_COST = arith.constant 1099511627776 : i64
    %c64 = arith.constant 64 : i64
    %M_REPEAT = arith.constant 3 : i64
    %strat_1 = layout.load %cc, @zstd_cctx::@strat : !llvm.ptr -> i64
    %stream_def_1:4 = func.call @stream_def(%st) : (i64) -> (!llvm.ptr, i64, i64, i64)
    %defok_1 = arith.cmpi sle, %maxv, %stream_def_1#2 : i64
    %t1 = arith.cmpi eq, %mostfreq, %nseq : i64
    %if_1:2 = scf.if %t1 -> (i64, i1) {
      %t2 = arith.cmpi sle, %nseq, %c2 : i64
      %t3 = arith.andi %defok_1, %t2 : i1
      %if_2:2 = scf.if %t3 -> (i64, i1) {
        scf.yield %M_BASIC, %true : i64, i1
      } else {
        scf.yield %c0, %false : i64, i1
      }
      %t4 = arith.xori %if_2#1, %true : i1
      %if_3:2 = scf.if %t4 -> (i64, i1) {
        scf.yield %M_RLE, %true : i64, i1
      } else {
        scf.yield %if_2#0, %if_2#1 : i64, i1
      }
      scf.yield %if_3#0, %if_3#1 : i64, i1
    } else {
      scf.yield %c0, %false : i64, i1
    }
    %t5 = arith.xori %if_1#1, %true : i1
    %if_4:2 = scf.if %t5 -> (i64, i1) {
      %t6 = arith.cmpi slt, %strat_1, %S_LAZY : i64
      %if_5:2 = scf.if %t6 -> (i64, i1) {
        %if_6:2 = scf.if %defok_1 -> (i64, i1) {
          %mult_1 = arith.subi %c10, %strat_1 : i64
          %t7 = arith.shli %c1, %stream_def_1#1 : i64
          %t8 = arith.muli %t7, %mult_1 : i64
          %dynmin_1 = arith.shrui %t8, %c3 : i64
          %t9 = arith.cmpi slt, %nseq, %dynmin_1 : i64
          %t10 = arith.subi %stream_def_1#1, %c1 : i64
          %t11 = arith.shrui %nseq, %t10 : i64
          %t12 = arith.cmpi slt, %mostfreq, %t11 : i64
          %t13 = arith.ori %t9, %t12 : i1
          %if_7:2 = scf.if %t13 -> (i64, i1) {
            scf.yield %M_BASIC, %true : i64, i1
          } else {
            scf.yield %if_1#0, %if_1#1 : i64, i1
          }
          scf.yield %if_7#0, %if_7#1 : i64, i1
        } else {
          scf.yield %if_1#0, %if_1#1 : i64, i1
        }
        %t14 = arith.xori %if_6#1, %true : i1
        %if_8:2 = scf.if %t14 -> (i64, i1) {
          scf.yield %M_COMPRESSED, %true : i64, i1
        } else {
          scf.yield %if_6#0, %if_6#1 : i64, i1
        }
        scf.yield %if_8#0, %if_8#1 : i64, i1
      } else {
        scf.yield %if_1#0, %if_1#1 : i64, i1
      }
      %t15 = arith.xori %if_5#1, %true : i1
      %if_9:2 = scf.if %t15 -> (i64, i1) {
        %basic_1 = scf.if %defok_1 -> (i64) {
          %t16 = func.call @cross_entropy_cost(%stream_def_1#0, %stream_def_1#1, %count, %maxv) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
          scf.yield %t16 : i64
        } else {
          scf.yield %BIG_COST : i64
        }
        %fse_1 = layout.addr %es, @zstd_es::@fse[%st] : !llvm.ptr
        %t19 = layout.load %fse_1, @zstd_fse_state::@valid : !llvm.ptr -> i64
        %t20 = arith.cmpi ne, %t19, %c0 : i64
        %repeat_1 = scf.if %t20 -> (i64) {
          %t21 = arith.muli %c64, %st : i64
          %t23 = layout.addr %es, @zstd_es::@norm[%t21] : !llvm.ptr
          %t27 = layout.load %fse_1, @zstd_fse_state::@log : !llvm.ptr -> i64
          %t31 = layout.load %fse_1, @zstd_fse_state::@maxsym : !llvm.ptr -> i64
          %repeat_2 = func.call @fse_bit_cost(%t23, %t27, %t31, %count, %maxv) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
          scf.yield %repeat_2 : i64
        } else {
          scf.yield %BIG_COST : i64
        }
        %t32 = func.call @ncount_cost(%cc, %count, %maxv, %nseq, %stream_def_1#3) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
        %t33 = arith.shli %t32, %c3 : i64
        %t34 = func.call @entropy_cost(%count, %maxv, %nseq) : (!llvm.ptr, i64, i64) -> i64
        %comp_1 = arith.addi %t33, %t34 : i64
        %t35 = arith.cmpi sle, %basic_1, %repeat_1 : i64
        %t36 = arith.cmpi sle, %basic_1, %comp_1 : i64
        %t37 = arith.andi %t35, %t36 : i1
        %if_10:2 = scf.if %t37 -> (i64, i1) {
          scf.yield %M_BASIC, %true : i64, i1
        } else {
          scf.yield %if_5#0, %if_5#1 : i64, i1
        }
        %t38 = arith.xori %if_10#1, %true : i1
        %if_11:2 = scf.if %t38 -> (i64, i1) {
          %t39 = arith.cmpi sle, %repeat_1, %comp_1 : i64
          %if_12:2 = scf.if %t39 -> (i64, i1) {
            scf.yield %M_REPEAT, %true : i64, i1
          } else {
            scf.yield %if_10#0, %if_10#1 : i64, i1
          }
          %t40 = arith.xori %if_12#1, %true : i1
          %if_13:2 = scf.if %t40 -> (i64, i1) {
            scf.yield %M_COMPRESSED, %true : i64, i1
          } else {
            scf.yield %if_12#0, %if_12#1 : i64, i1
          }
          scf.yield %if_13#0, %if_13#1 : i64, i1
        } else {
          scf.yield %if_10#0, %if_10#1 : i64, i1
        }
        scf.yield %if_11#0, %if_11#1 : i64, i1
      } else {
        scf.yield %if_5#0, %if_5#1 : i64, i1
      }
      scf.yield %if_9#0, %if_9#1 : i64, i1
    } else {
      scf.yield %if_1#0, %if_1#1 : i64, i1
    }
    return %if_4#0 : i64
  }

  // Sequences section (RFC 8878 3.1.1.3.2): count, modes, table
  // descriptions and the interleaved FSE bitstream; updates the history and
  // tables in es.  Bytes written, -1 when out of room, -2 when the reference
  // encoder would refuse the block (last table description + bitstream < 4
  // bytes).
  func.func private @compress_sequences(%cc: !llvm.ptr, %es: !llvm.ptr, %seq0: i64, %nseq: i64, %out: !llvm.ptr, %cap: i64) -> i64 {
    %false = arith.constant false
    %c0 = arith.constant 0 : i64
    %c4 = arith.constant 4 : i64
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %true = arith.constant true
    %c128 = arith.constant 128 : i64
    %c32512 = arith.constant 32512 : i64
    %c8 = arith.constant 8 : i64
    %c2 = arith.constant 2 : i64
    %c255 = arith.constant 255 : i64
    %c3 = arith.constant 3 : i64
    %ct_size = layout.size @zstd_ct
    %c64 = arith.constant 64 : i64
    %M_RLE = arith.constant 1 : i64
    %M_BASIC = arith.constant 0 : i64
    %M_REPEAT = arith.constant 3 : i64
    %c2048 = arith.constant 2048 : i64
    %c6 = arith.constant 6 : i64
    %cm2 = arith.constant -2 : i64
    %t1 = arith.cmpi slt, %cap, %c4 : i64
    %if_1:2 = scf.if %t1 -> (i64, i1) {
      scf.yield %cm1, %true : i64, i1
    } else {
      scf.yield %c0, %false : i64, i1
    }
    %t2 = arith.xori %if_1#1, %true : i1
    %if_2:2 = scf.if %t2 -> (i64, i1) {
      %t3 = arith.cmpi slt, %nseq, %c128 : i64
      %op_1 = scf.if %t3 -> (i64) {
        func.call @st8(%out, %c0, %nseq) : (!llvm.ptr, i64, i64) -> ()
        scf.yield %c1 : i64
      } else {
        %t4 = arith.cmpi slt, %nseq, %c32512 : i64
        %op_2 = scf.if %t4 -> (i64) {
          %t5 = arith.shrui %nseq, %c8 : i64
          %t6 = arith.addi %t5, %c128 : i64
          func.call @st8(%out, %c0, %t6) : (!llvm.ptr, i64, i64) -> ()
          func.call @st8(%out, %c1, %nseq) : (!llvm.ptr, i64, i64) -> ()
          scf.yield %c2 : i64
        } else {
          func.call @st8(%out, %c0, %c255) : (!llvm.ptr, i64, i64) -> ()
          %t7 = arith.subi %nseq, %c32512 : i64
          func.call @wr16(%out, %c1, %t7) : (!llvm.ptr, i64, i64) -> ()
          scf.yield %c3 : i64
        }
        scf.yield %op_2 : i64
      }
      %t8 = arith.cmpi eq, %nseq, %c0 : i64
      %if_3:2 = scf.if %t8 -> (i64, i1) {
        scf.yield %op_1, %true : i64, i1
      } else {
        scf.yield %if_1#0, %if_1#1 : i64, i1
      }
      %t9 = arith.xori %if_3#1, %true : i1
      %if_4:3 = scf.if %t9 -> (i64, i64, i1) {
        %seq_1 = layout.load %cc, @zstd_cctx::@seq : !llvm.ptr -> !llvm.ptr
        %codes_1 = layout.load %cc, @zstd_cctx::@codes : !llvm.ptr -> !llvm.ptr
        %vals_1 = layout.load %cc, @zstd_cctx::@vals : !llvm.ptr -> !llvm.ptr
        %ofc_1 = llvm.getelementptr %codes_1[%nseq] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %mlc_1 = llvm.getelementptr %ofc_1[%nseq] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %counts = layout.load %cc, @zstd_cctx::@count : !llvm.ptr -> !llvm.ptr
        %ocount = llvm.getelementptr %counts[64] : (!llvm.ptr) -> !llvm.ptr, i32
        %mcount = llvm.getelementptr %counts[128] : (!llvm.ptr) -> !llvm.ptr, i32
        %c768 = arith.constant 768 : i64
        %zero = arith.constant 0 : i8
        %cleared = llvm.call @memset(%counts, %zero, %c768) : (!llvm.ptr, i8, i64) -> !llvm.ptr
        %rep_1 = layout.addr %es, @zstd_es::@rep : !llvm.ptr
        %r0 = func.call @ld64(%rep_1, %c0) : (!llvm.ptr, i64) -> i64
        %r1 = func.call @ld64(%rep_1, %c1) : (!llvm.ptr, i64) -> i64
        %r2 = func.call @ld64(%rep_1, %c2) : (!llvm.ptr, i64) -> i64
        %history:3 = scf.for %i_1 = %c0 to %nseq step %c1 iter_args(%a0 = %r0, %a1 = %r1, %a2 = %r2) -> (i64, i64, i64) : i64 {
          %k_1 = arith.addi %seq0, %i_1 : i64
          %t12 = arith.muli %c3, %k_1 : i64
          %ll_1 = func.call @ld32(%seq_1, %t12) : (!llvm.ptr, i64) -> i64
          %t13 = arith.muli %c3, %k_1 : i64
          %t14 = arith.addi %t13, %c1 : i64
          %ml_1 = func.call @ld32(%seq_1, %t14) : (!llvm.ptr, i64) -> i64
          %t15 = arith.muli %c3, %k_1 : i64
          %t16 = arith.addi %t15, %c2 : i64
          %dist_1 = func.call @ld32(%seq_1, %t16) : (!llvm.ptr, i64) -> i64
          %value:3 = func.call @offval(%a0, %a1, %a2, %ll_1, %dist_1) : (i64, i64, i64, i64, i64) -> (i64, i64, i64)
          %t17 = func.call @ll_code(%ll_1) : (i64) -> i64
          func.call @st8(%codes_1, %i_1, %t17) : (!llvm.ptr, i64, i64) -> ()
          %t18 = arith.subi %ml_1, %c3 : i64
          %t19 = func.call @ml_code(%t18) : (i64) -> i64
          func.call @st8(%mlc_1, %i_1, %t19) : (!llvm.ptr, i64, i64) -> ()
          %t20 = func.call @highbit(%value#0) : (i64) -> i64
          func.call @st8(%ofc_1, %i_1, %t20) : (!llvm.ptr, i64, i64) -> ()
          func.call @hist_add(%counts, %t17) : (!llvm.ptr, i64) -> ()
          func.call @hist_add(%ocount, %t20) : (!llvm.ptr, i64) -> ()
          func.call @hist_add(%mcount, %t19) : (!llvm.ptr, i64) -> ()
          %t21 = arith.muli %c3, %i_1 : i64
          func.call @st32(%vals_1, %t21, %ll_1) : (!llvm.ptr, i64, i64) -> ()
          %t22 = arith.muli %c3, %i_1 : i64
          %t23 = arith.addi %t22, %c1 : i64
          func.call @st32(%vals_1, %t23, %value#0) : (!llvm.ptr, i64, i64) -> ()
          %t24 = arith.muli %c3, %i_1 : i64
          %t25 = arith.addi %t24, %c2 : i64
          %t26 = arith.subi %ml_1, %c3 : i64
          func.call @st32(%vals_1, %t25, %t26) : (!llvm.ptr, i64, i64) -> ()
          scf.yield %dist_1, %value#1, %value#2 : i64, i64, i64
        }
        func.call @st64(%rep_1, %c0, %history#0) : (!llvm.ptr, i64, i64) -> ()
        func.call @st64(%rep_1, %c1, %history#1) : (!llvm.ptr, i64, i64) -> ()
        func.call @st64(%rep_1, %c2, %history#2) : (!llvm.ptr, i64, i64) -> ()
        %op_3 = arith.addi %op_1, %c1 : i64
        %cts_1 = layout.load %cc, @zstd_cctx::@ct : !llvm.ptr -> !llvm.ptr
        %w_1:6 = scf.while (%rv0_2 = %if_3#0, %ret_1 = %if_3#1, %op_4 = %op_3, %lastnc_1 = %c0, %modes_1 = %c0, %st_1 = %c0) : (i64, i1, i64, i64, i64, i64) -> (i64, i1, i64, i64, i64, i64) {
          %t27 = arith.xori %ret_1, %true : i1
          %t28 = arith.cmpi slt, %st_1, %c3 : i64
          %t29 = arith.andi %t27, %t28 : i1
          scf.condition(%t29) %rv0_2, %ret_1, %op_4, %lastnc_1, %modes_1, %st_1 : i64, i1, i64, i64, i64, i64
        } do {
        ^bb0(%rv0_3: i64, %ret_2: i1, %op_5: i64, %lastnc_2: i64, %modes_2: i64, %st_2: i64):
          %t30 = arith.cmpi eq, %st_2, %c0 : i64
          %t31 = arith.cmpi eq, %st_2, %c1 : i64
          %t32 = arith.select %t31, %ofc_1, %mlc_1 : !llvm.ptr
          %cp_1 = arith.select %t30, %codes_1, %t32 : !llvm.ptr
          %t33 = arith.muli %st_2, %ct_size : i64
          %ct_1 = llvm.getelementptr %cts_1[%t33] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %stream_def_1:4 = func.call @stream_def(%st_2) : (i64) -> (!llvm.ptr, i64, i64, i64)
          %count_index = arith.muli %c64, %st_2 : i64
          %count_1 = llvm.getelementptr %counts[%count_index] : (!llvm.ptr, i64) -> !llvm.ptr, i32
          %hist_1:2 = func.call @hist_summary(%count_1, %c64) : (!llvm.ptr, i64) -> (i64, i64)
          %mode_1 = func.call @select_mode(%cc, %es, %st_2, %count_1, %hist_1#0, %hist_1#1, %nseq) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64) -> i64
          %fse_1 = layout.addr %es, @zstd_es::@fse[%st_2] : !llvm.ptr
          %t35 = arith.muli %c64, %st_2 : i64
          %enorm_1 = layout.addr %es, @zstd_es::@norm[%t35] : !llvm.ptr
          %t37 = arith.cmpi eq, %mode_1, %M_RLE : i64
          %if_5:4 = scf.if %t37 -> (i64, i1, i64, i64) {
            %t38 = arith.addi %op_5, %c1 : i64
            %t39 = arith.cmpi sgt, %t38, %cap : i64
            %if_6:2 = scf.if %t39 -> (i64, i1) {
              scf.yield %cm1, %true : i64, i1
            } else {
              scf.yield %rv0_3, %ret_2 : i64, i1
            }
            %t40 = arith.xori %if_6#1, %true : i1
            %op_6 = scf.if %t40 -> (i64) {
              %t41 = func.call @ld8(%cp_1, %c0) : (!llvm.ptr, i64) -> i64
              func.call @st8(%out, %op_5, %t41) : (!llvm.ptr, i64, i64) -> ()
              %op_7 = arith.addi %op_5, %c1 : i64
              %t42 = func.call @ld8(%cp_1, %c0) : (!llvm.ptr, i64) -> i64
              func.call @fse_build_rle(%ct_1, %t42) : (!llvm.ptr, i64) -> ()
              layout.store %c0, %fse_1, @zstd_fse_state::@valid : i64, !llvm.ptr
              scf.yield %op_7 : i64
            } else {
              scf.yield %op_5 : i64
            }
            scf.yield %if_6#0, %if_6#1, %op_6, %lastnc_2 : i64, i1, i64, i64
          } else {
            %t43 = arith.cmpi eq, %mode_1, %M_BASIC : i64
            %if_7:4 = scf.if %t43 -> (i64, i1, i64, i64) {
              func.call @fse_build(%cc, %ct_1, %stream_def_1#0, %stream_def_1#2, %stream_def_1#1) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> ()
              layout.store %c0, %fse_1, @zstd_fse_state::@valid : i64, !llvm.ptr
              scf.yield %rv0_3, %ret_2, %op_5, %lastnc_2 : i64, i1, i64, i64
            } else {
              %t44 = arith.cmpi eq, %mode_1, %M_REPEAT : i64
              %if_8:4 = scf.if %t44 -> (i64, i1, i64, i64) {
                %t46 = layout.load %fse_1, @zstd_fse_state::@maxsym : !llvm.ptr -> i64
                %t48 = layout.load %fse_1, @zstd_fse_state::@log : !llvm.ptr -> i64
                func.call @fse_build(%cc, %ct_1, %enorm_1, %t46, %t48) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> ()
                scf.yield %rv0_3, %ret_2, %op_5, %lastnc_2 : i64, i1, i64, i64
              } else {
                %tl_1 = func.call @fse_optimal_log(%stream_def_1#3, %nseq, %hist_1#0, %c2) : (i64, i64, i64, i64) -> i64
                %t49 = arith.subi %nseq, %c1 : i64
                %lastc_1 = func.call @ld8(%cp_1, %t49) : (!llvm.ptr, i64) -> i64
                %t50 = func.call @ld32(%count_1, %lastc_1) : (!llvm.ptr, i64) -> i64
                %t51 = arith.cmpi sgt, %t50, %c1 : i64
                %n1_1 = scf.if %t51 -> (i64) {
                  %t52 = func.call @ld32(%count_1, %lastc_1) : (!llvm.ptr, i64) -> i64
                  %t53 = arith.subi %t52, %c1 : i64
                  func.call @st32(%count_1, %lastc_1, %t53) : (!llvm.ptr, i64, i64) -> ()
                  %n1_2 = arith.subi %nseq, %c1 : i64
                  scf.yield %n1_2 : i64
                } else {
                  scf.yield %nseq : i64
                }
                %t54 = arith.cmpi sge, %n1_1, %c2048 : i64
                %t55 = arith.extui %t54 : i1 to i64
                %t56 = func.call @fse_normalize(%enorm_1, %tl_1, %count_1, %n1_1, %hist_1#0, %t55) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64) -> i64
                %t57 = arith.cmpi ne, %t56, %c0 : i64
                %if_9:2 = scf.if %t57 -> (i64, i1) {
                  scf.yield %cm1, %true : i64, i1
                } else {
                  scf.yield %rv0_3, %ret_2 : i64, i1
                }
                %t58 = arith.xori %if_9#1, %true : i1
                %if_10:4 = scf.if %t58 -> (i64, i1, i64, i64) {
                  %t59 = llvm.getelementptr %out[%op_5] : (!llvm.ptr, i64) -> !llvm.ptr, i8
                  %t60 = arith.subi %cap, %op_5 : i64
                  %nc_1 = func.call @fse_write_ncount(%t59, %t60, %enorm_1, %hist_1#0, %tl_1) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
                  %t61 = arith.cmpi slt, %nc_1, %c0 : i64
                  %if_11:2 = scf.if %t61 -> (i64, i1) {
                    scf.yield %cm1, %true : i64, i1
                  } else {
                    scf.yield %if_9#0, %if_9#1 : i64, i1
                  }
                  %t62 = arith.xori %if_11#1, %true : i1
                  %if_12:2 = scf.if %t62 -> (i64, i64) {
                    %op_8 = arith.addi %op_5, %nc_1 : i64
                    func.call @fse_build(%cc, %ct_1, %enorm_1, %hist_1#0, %tl_1) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> ()
                    layout.store %c1, %fse_1, @zstd_fse_state::@valid : i64, !llvm.ptr
                    layout.store %tl_1, %fse_1, @zstd_fse_state::@log : i64, !llvm.ptr
                    layout.store %hist_1#0, %fse_1, @zstd_fse_state::@maxsym : i64, !llvm.ptr
                    scf.yield %op_8, %nc_1 : i64, i64
                  } else {
                    scf.yield %op_5, %lastnc_2 : i64, i64
                  }
                  scf.yield %if_11#0, %if_11#1, %if_12#0, %if_12#1 : i64, i1, i64, i64
                } else {
                  scf.yield %if_9#0, %if_9#1, %op_5, %lastnc_2 : i64, i1, i64, i64
                }
                scf.yield %if_10#0, %if_10#1, %if_10#2, %if_10#3 : i64, i1, i64, i64
              }
              scf.yield %if_8#0, %if_8#1, %if_8#2, %if_8#3 : i64, i1, i64, i64
            }
            scf.yield %if_7#0, %if_7#1, %if_7#2, %if_7#3 : i64, i1, i64, i64
          }
          %t65 = arith.xori %if_5#1, %true : i1
          %modes_3 = scf.if %t65 -> (i64) {
            %t66 = arith.muli %c2, %st_2 : i64
            %t67 = arith.subi %c6, %t66 : i64
            %t68 = arith.shli %mode_1, %t67 : i64
            %modes_4 = arith.ori %modes_2, %t68 : i64
            scf.yield %modes_4 : i64
          } else {
            scf.yield %modes_2 : i64
          }
          %st_3 = arith.addi %st_2, %c1 : i64
          scf.yield %if_5#0, %if_5#1, %if_5#2, %if_5#3, %modes_3, %st_3 : i64, i1, i64, i64, i64, i64
        }
        %t69 = arith.xori %w_1#1, %true : i1
        %if_13:2 = scf.if %t69 -> (i64, i1) {
          func.call @st8(%out, %op_1, %w_1#4) : (!llvm.ptr, i64, i64) -> ()
          %bs_1 = func.call @encode_seqs(%cc, %nseq, %out, %w_1#2, %cap) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
          %t70 = arith.cmpi slt, %bs_1, %c0 : i64
          %if_14:2 = scf.if %t70 -> (i64, i1) {
            scf.yield %cm1, %true : i64, i1
          } else {
            scf.yield %w_1#0, %w_1#1 : i64, i1
          }
          %t71 = arith.xori %if_14#1, %true : i1
          %if_15:2 = scf.if %t71 -> (i64, i1) {
            %t72 = arith.cmpi ne, %w_1#3, %c0 : i64
            %t73 = arith.addi %w_1#3, %bs_1 : i64
            %t74 = arith.cmpi slt, %t73, %c4 : i64
            %t75 = arith.andi %t72, %t74 : i1
            %if_16:2 = scf.if %t75 -> (i64, i1) {
              scf.yield %cm2, %true : i64, i1
            } else {
              scf.yield %if_14#0, %if_14#1 : i64, i1
            }
            %t76 = arith.xori %if_16#1, %true : i1
            %if_17:2 = scf.if %t76 -> (i64, i1) {
              %rv0_9 = arith.addi %w_1#2, %bs_1 : i64
              scf.yield %rv0_9, %true : i64, i1
            } else {
              scf.yield %if_16#0, %if_16#1 : i64, i1
            }
            scf.yield %if_17#0, %if_17#1 : i64, i1
          } else {
            scf.yield %if_14#0, %if_14#1 : i64, i1
          }
          scf.yield %if_15#0, %if_15#1 : i64, i1
        } else {
          scf.yield %w_1#0, %w_1#1 : i64, i1
        }
        scf.yield %w_1#2, %if_13#0, %if_13#1 : i64, i64, i1
      } else {
        scf.yield %op_1, %if_3#0, %if_3#1 : i64, i64, i1
      }
      scf.yield %if_4#1, %if_4#2 : i64, i1
    } else {
      scf.yield %if_1#0, %if_1#1 : i64, i1
    }
    return %if_2#0 : i64
  }

  func.func private @low_bits(%v: i64, %n: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %top = arith.shli %c1, %n : i64
    %mask = arith.subi %top, %c1 : i64
    %bits = arith.andi %v, %mask : i64
    return %bits : i64
  }

  func.func private @pack_three(%a: i64, %na: i64, %b: i64, %nb: i64, %c: i64, %nc: i64) -> (i64, i64) {
    %va = func.call @low_bits(%a, %na) : (i64, i64) -> i64
    %vb = func.call @low_bits(%b, %nb) : (i64, i64) -> i64
    %vc = func.call @low_bits(%c, %nc) : (i64, i64) -> i64
    %n = arith.addi %na, %nb : i64
    %sb = arith.shli %vb, %na : i64
    %sc = arith.shli %vc, %n : i64
    %ab = arith.ori %va, %sb : i64
    %abc = arith.ori %ab, %sc : i64
    %total = arith.addi %n, %nc : i64
    return %abc, %total : i64, i64
  }

  func.func private @seq_extra(%vals: !llvm.ptr, %i: i64, %lc: i64, %mc: i64, %oc: i64) -> (i64, i64) {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %ll_bits = llvm.mlir.addressof @LL_BITS : !llvm.ptr
    %ml_bits = llvm.mlir.addressof @ML_BITS : !llvm.ptr
    %k = arith.muli %c3, %i : i64
    %j = arith.addi %k, %c1 : i64
    %l = arith.addi %k, %c2 : i64
    %ll = func.call @ld32(%vals, %k) : (!llvm.ptr, i64) -> i64
    %ov = func.call @ld32(%vals, %j) : (!llvm.ptr, i64) -> i64
    %ml = func.call @ld32(%vals, %l) : (!llvm.ptr, i64) -> i64
    %ln = func.call @ld8(%ll_bits, %lc) : (!llvm.ptr, i64) -> i64
    %mn = func.call @ld8(%ml_bits, %mc) : (!llvm.ptr, i64) -> i64
    %extra:2 = func.call @pack_three(%ll, %ln, %ml, %mn, %ov, %oc) : (i64, i64, i64, i64, i64, i64) -> (i64, i64)
    return %extra#0, %extra#1 : i64, i64
  }

  // ZSTD_encodeSequences: last sequence initialises the states, then
  // sequences from last to first: offset, match length, literal length
  // symbols, then their extra bits; states flushed ML, OF, LL.
  func.func private @encode_seqs(%cc: !llvm.ptr, %nseq: i64, %out: !llvm.ptr, %op: i64, %cap: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c64 = arith.constant 64 : i64
    %ct_size = layout.size @zstd_ct
    %llc = layout.load %cc, @zstd_cctx::@codes : !llvm.ptr -> !llvm.ptr
    %vals = layout.load %cc, @zstd_cctx::@vals : !llvm.ptr -> !llvm.ptr
    %ofc = llvm.getelementptr %llc[%nseq] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %mlc = llvm.getelementptr %ofc[%nseq] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %ctll = layout.load %cc, @zstd_cctx::@ct : !llvm.ptr -> !llvm.ptr
    %ctof = llvm.getelementptr %ctll[%ct_size] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %ctml = llvm.getelementptr %ctof[%ct_size] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %buf = llvm.getelementptr %out[%op] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %limit = arith.subi %cap, %op : i64
    %last = arith.subi %nseq, %c1 : i64
    %mlast = func.call @ld8(%mlc, %last) : (!llvm.ptr, i64) -> i64
    %olast = func.call @ld8(%ofc, %last) : (!llvm.ptr, i64) -> i64
    %llast = func.call @ld8(%llc, %last) : (!llvm.ptr, i64) -> i64
    %m0 = func.call @fse_init(%ctml, %mlast) : (!llvm.ptr, i64) -> i64
    %o0 = func.call @fse_init(%ctof, %olast) : (!llvm.ptr, i64) -> i64
    %l0 = func.call @fse_init(%ctll, %llast) : (!llvm.ptr, i64) -> i64
    %init:2 = func.call @seq_extra(%vals, %last, %llast, %mlast, %olast) : (!llvm.ptr, i64, i64, i64, i64) -> (i64, i64)
    %start:3 = func.call @flush_word(%buf, %c0, %init#0, %init#1) : (!llvm.ptr, i64, i64, i64) -> (i64, i64, i64)
    %s:7 = scf.while (%i = %last, %o = %o0, %m = %m0, %l = %l0, %pos = %start#0, %acc = %start#1, %nb = %start#2) : (i64, i64, i64, i64, i64, i64, i64) -> (i64, i64, i64, i64, i64, i64, i64) {
      %room = arith.cmpi slt, %pos, %limit : i64
      %any = arith.cmpi sgt, %i, %c0 : i64
      %more = arith.andi %room, %any : i1
      scf.condition(%more) %i, %o, %m, %l, %pos, %acc, %nb : i64, i64, i64, i64, i64, i64, i64
    } do {
    ^bb0(%i: i64, %o: i64, %m: i64, %l: i64, %pos: i64, %acc: i64, %nb: i64):
      %j = arith.subi %i, %c1 : i64
      %lc = func.call @ld8(%llc, %j) : (!llvm.ptr, i64) -> i64
      %oc = func.call @ld8(%ofc, %j) : (!llvm.ptr, i64) -> i64
      %mc = func.call @ld8(%mlc, %j) : (!llvm.ptr, i64) -> i64
      %os:2 = func.call @fse_step(%ctof, %o, %oc) : (!llvm.ptr, i64, i64) -> (i64, i64)
      %ms:2 = func.call @fse_step(%ctml, %m, %mc) : (!llvm.ptr, i64, i64) -> (i64, i64)
      %ls:2 = func.call @fse_step(%ctll, %l, %lc) : (!llvm.ptr, i64, i64) -> (i64, i64)
      %symbols:2 = func.call @pack_three(%o, %os#1, %m, %ms#1, %l, %ls#1) : (i64, i64, i64, i64, i64, i64) -> (i64, i64)
      %extra:2 = func.call @seq_extra(%vals, %j, %lc, %mc, %oc) : (!llvm.ptr, i64, i64, i64, i64) -> (i64, i64)
      %symbits = arith.shli %symbols#0, %nb : i64
      %prefix = arith.ori %acc, %symbits : i64
      %n = arith.addi %nb, %symbols#1 : i64
      %morebits = arith.shli %extra#0, %n : i64
      %word = arith.ori %prefix, %morebits : i64
      %total = arith.addi %n, %extra#1 : i64
      %full = arith.cmpi uge, %total, %c64 : i64
      %tail:3 = scf.if %full -> (i64, i64, i64) {
        func.call @wr64(%buf, %pos, %word) : (!llvm.ptr, i64, i64) -> ()
        %p = arith.addi %pos, %c8 : i64
        %used = arith.subi %c64, %n : i64
        %high = arith.shrui %extra#0, %used : i64
        %remaining = arith.subi %total, %c64 : i64
        scf.yield %p, %high, %remaining : i64, i64, i64
      } else {
        scf.yield %pos, %word, %total : i64, i64, i64
      }
      %f:3 = func.call @flush_word(%buf, %tail#0, %tail#1, %tail#2) : (!llvm.ptr, i64, i64, i64) -> (i64, i64, i64)
      scf.yield %j, %os#0, %ms#0, %ls#0, %f#0, %f#1, %f#2 : i64, i64, i64, i64, i64, i64, i64
    }
    %mlog = layout.load %ctml, @zstd_ct::@log : !llvm.ptr -> i64
    %olog = layout.load %ctof, @zstd_ct::@log : !llvm.ptr -> i64
    %llog = layout.load %ctll, @zstd_ct::@log : !llvm.ptr -> i64
    %states:2 = func.call @pack_three(%s#2, %mlog, %s#1, %olog, %s#3, %llog) : (i64, i64, i64, i64, i64, i64) -> (i64, i64)
    %sb = arith.shli %states#0, %s#6 : i64
    %final = arith.ori %s#5, %sb : i64
    %width = arith.addi %s#6, %states#1 : i64
    %size = func.call @end_word(%buf, %limit, %s#4, %final, %width) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    return %size : i64
  }

  // Compressed block content (literals + sequences sections); size, or
  // negative when it does not fit or must not be used.
  func.func private @encode_body(%cc: !llvm.ptr, %es: !llvm.ptr, %seq0: i64, %nseq: i64, %lits: !llvm.ptr, %nlit: i64, %out: !llvm.ptr, %cap: i64) -> i64 {
    %false = arith.constant false
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %true = arith.constant true
    %l_1 = func.call @compress_literals(%cc, %es, %lits, %nlit, %out, %cap) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %t1 = arith.cmpi slt, %l_1, %c0 : i64
    %if_1:2 = scf.if %t1 -> (i64, i1) {
      scf.yield %cm1, %true : i64, i1
    } else {
      scf.yield %c0, %false : i64, i1
    }
    %t2 = arith.xori %if_1#1, %true : i1
    %if_2:2 = scf.if %t2 -> (i64, i1) {
      %t3 = llvm.getelementptr %out[%l_1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %t4 = arith.subi %cap, %l_1 : i64
      %s_1 = func.call @compress_sequences(%cc, %es, %seq0, %nseq, %t3, %t4) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %t5 = arith.cmpi slt, %s_1, %c0 : i64
      %if_3:2 = scf.if %t5 -> (i64, i1) {
        scf.yield %cm1, %true : i64, i1
      } else {
        scf.yield %if_1#0, %if_1#1 : i64, i1
      }
      %t6 = arith.xori %if_3#1, %true : i1
      %if_4:2 = scf.if %t6 -> (i64, i1) {
        %rv0_3 = arith.addi %l_1, %s_1 : i64
        scf.yield %rv0_3, %true : i64, i1
      } else {
        scf.yield %if_3#0, %if_3#1 : i64, i1
      }
      scf.yield %if_4#0, %if_4#1 : i64, i1
    } else {
      scf.yield %if_1#0, %if_1#1 : i64, i1
    }
    return %if_2#0 : i64
  }

  func.func private @all_equal(%p: !llvm.ptr, %n: i64) -> i1 {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i64
    %next = llvm.getelementptr %p[1] : (!llvm.ptr) -> !llvm.ptr, i8
    %count = arith.subi %n, %c1 : i64
    %diff = llvm.call @memcmp(%p, %next, %count) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %same = arith.cmpi eq, %diff, %c0 : i32
    return %same : i1
  }

  // Block header (RFC 8878 3.1.1.2) then n bytes of body; new op or -1.
  func.func private @put_block(%dst: !llvm.ptr, %cap: i64, %op: i64, %hdr: i64, %body: !llvm.ptr, %n: i64) -> i64 {
    %false = arith.constant false
    %c0 = arith.constant 0 : i64
    %c3 = arith.constant 3 : i64
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %true = arith.constant true
    %c2 = arith.constant 2 : i64
    %c16 = arith.constant 16 : i64
    %t1 = arith.cmpi slt, %op, %c0 : i64
    %t2 = arith.addi %op, %c3 : i64
    %t3 = arith.addi %t2, %n : i64
    %t4 = arith.cmpi sgt, %t3, %cap : i64
    %t5 = arith.ori %t1, %t4 : i1
    %if_1:2 = scf.if %t5 -> (i64, i1) {
      scf.yield %cm1, %true : i64, i1
    } else {
      scf.yield %c0, %false : i64, i1
    }
    %t6 = arith.xori %if_1#1, %true : i1
    %if_2:2 = scf.if %t6 -> (i64, i1) {
      func.call @wr16(%dst, %op, %hdr) : (!llvm.ptr, i64, i64) -> ()
      %t7 = arith.addi %op, %c2 : i64
      %t8 = arith.shrui %hdr, %c16 : i64
      func.call @st8(%dst, %t7, %t8) : (!llvm.ptr, i64, i64) -> ()
      %t9 = arith.addi %op, %c3 : i64
      %t10 = llvm.getelementptr %dst[%t9] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %t11 = llvm.call @memcpy(%t10, %body, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %t12 = arith.addi %op, %c3 : i64
      %rv0_2 = arith.addi %t12, %n : i64
      scf.yield %rv0_2, %true : i64, i1
    } else {
      scf.yield %if_1#0, %if_1#1 : i64, i1
    }
    return %if_2#0 : i64
  }

  // src[spos, spos + slen) as an RLE block when all bytes are equal (and
  // slen > 1), else as a raw block; new op or -1.
  func.func private @emit_stored(%cc: !llvm.ptr, %dst: !llvm.ptr, %cap: i64, %op: i64, %spos: i64, %slen: i64, %last: i64) -> i64 {
    %false = arith.constant false
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %true = arith.constant true
    %t1 = layout.load %cc, @zstd_cctx::@src : !llvm.ptr -> !llvm.ptr
    %src_1 = llvm.getelementptr %t1[%spos] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %t2 = arith.cmpi sgt, %slen, %c1 : i64
    %t3 = scf.if %t2 -> (i1) {
      %t4 = func.call @all_equal(%src_1, %slen) : (!llvm.ptr, i64) -> i1
      scf.yield %t4 : i1
    } else {
      scf.yield %false : i1
    }
    %if_1:2 = scf.if %t3 -> (i64, i1) {
      %t5 = arith.shli %c1, %c1 : i64
      %t6 = arith.addi %last, %t5 : i64
      %t7 = arith.shli %slen, %c3 : i64
      %t8 = arith.addi %t6, %t7 : i64
      %rv0_1 = func.call @put_block(%dst, %cap, %op, %t8, %src_1, %c1) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
      scf.yield %rv0_1, %true : i64, i1
    } else {
      scf.yield %c0, %false : i64, i1
    }
    %t9 = arith.xori %if_1#1, %true : i1
    %if_2:2 = scf.if %t9 -> (i64, i1) {
      %t10 = arith.shli %slen, %c3 : i64
      %t11 = arith.addi %last, %t10 : i64
      %rv0_2 = func.call @put_block(%dst, %cap, %op, %t11, %src_1, %slen) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
      scf.yield %rv0_2, %true : i64, i1
    } else {
      scf.yield %if_1#0, %if_1#1 : i64, i1
    }
    return %if_2#0 : i64
  }

  // Emit src[spos, spos + slen) as RLE, compressed (strictly smaller than
  // slen; entropy state committed) or raw; new op or -1.
  func.func private @emit_part(%cc: !llvm.ptr, %dst: !llvm.ptr, %cap: i64, %op: i64, %seq0: i64, %nseq: i64, %litoff: i64, %nlit: i64, %spos: i64, %slen: i64, %last: i64) -> i64 {
    %false = arith.constant false
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %true = arith.constant true
    %es_size = layout.size @zstd_es
    %c2 = arith.constant 2 : i64
    %t1 = layout.load %cc, @zstd_cctx::@src : !llvm.ptr -> !llvm.ptr
    %src_1 = llvm.getelementptr %t1[%spos] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %t2 = arith.cmpi sgt, %slen, %c1 : i64
    %t3 = scf.if %t2 -> (i1) {
      %t4 = func.call @all_equal(%src_1, %slen) : (!llvm.ptr, i64) -> i1
      scf.yield %t4 : i1
    } else {
      scf.yield %false : i1
    }
    %if_1:2 = scf.if %t3 -> (i64, i1) {
      %t5 = arith.shli %c1, %c1 : i64
      %t6 = arith.addi %last, %t5 : i64
      %t7 = arith.shli %slen, %c3 : i64
      %t8 = arith.addi %t6, %t7 : i64
      %rv0_1 = func.call @put_block(%dst, %cap, %op, %t8, %src_1, %c1) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
      scf.yield %rv0_1, %true : i64, i1
    } else {
      scf.yield %c0, %false : i64, i1
    }
    %t9 = arith.xori %if_1#1, %true : i1
    %if_2:2 = scf.if %t9 -> (i64, i1) {
      %es_1 = layout.load %cc, @zstd_cctx::@es : !llvm.ptr -> !llvm.ptr
      %es2_1 = layout.load %cc, @zstd_cctx::@es2 : !llvm.ptr -> !llvm.ptr
      %t10 = llvm.call @memcpy(%es2_1, %es_1, %es_size) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %out_1 = layout.load %cc, @zstd_cctx::@out : !llvm.ptr -> !llvm.ptr
      %t11 = layout.load %cc, @zstd_cctx::@lit : !llvm.ptr -> !llvm.ptr
      %stored = llvm.getelementptr %t11[%litoff] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %only_literals = arith.cmpi eq, %nseq, %c0 : i64
      %t12 = arith.select %only_literals, %src_1, %stored : !llvm.ptr
      %t13 = arith.subi %slen, %c1 : i64
      %c_1 = func.call @encode_body(%cc, %es2_1, %seq0, %nseq, %t12, %nlit, %out_1, %t13) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %t14 = arith.cmpi sgt, %c_1, %c0 : i64
      %if_3:2 = scf.if %t14 -> (i64, i1) {
        layout.store %es2_1, %cc, @zstd_cctx::@es : !llvm.ptr, !llvm.ptr
        layout.store %es_1, %cc, @zstd_cctx::@es2 : !llvm.ptr, !llvm.ptr
        %t16 = arith.shli %c2, %c1 : i64
        %t17 = arith.addi %last, %t16 : i64
        %t18 = arith.shli %c_1, %c3 : i64
        %t19 = arith.addi %t17, %t18 : i64
        %rv0_2 = func.call @put_block(%dst, %cap, %op, %t19, %out_1, %c_1) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
        scf.yield %rv0_2, %true : i64, i1
      } else {
        scf.yield %if_1#0, %if_1#1 : i64, i1
      }
      %t20 = arith.xori %if_3#1, %true : i1
      %if_4:2 = scf.if %t20 -> (i64, i1) {
        %t21 = arith.shli %slen, %c3 : i64
        %t22 = arith.addi %last, %t21 : i64
        %rv0_3 = func.call @put_block(%dst, %cap, %op, %t22, %src_1, %slen) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
        scf.yield %rv0_3, %true : i64, i1
      } else {
        scf.yield %if_3#0, %if_3#1 : i64, i1
      }
      scf.yield %if_4#0, %if_4#1 : i64, i1
    } else {
      scf.yield %if_1#0, %if_1#1 : i64, i1
    }
    return %if_2#0 : i64
  }

  // (literal offset, literal count, source length) of sequences [a, b); the
  // last partition also carries the block's trailing literals.
  func.func private @part_range(%cc: !llvm.ptr, %a: i64, %b: i64, %nseq: i64, %ntail: i64) -> (i64, i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %seq_1 = layout.load %cc, @zstd_cctx::@seq : !llvm.ptr -> !llvm.ptr
    %litoff_1 = scf.for %k_1 = %c0 to %a step %c1 iter_args(%litoff_2 = %c0) -> (i64) : i64 {
      %t1 = arith.muli %c3, %k_1 : i64
      %t2 = func.call @ld32(%seq_1, %t1) : (!llvm.ptr, i64) -> i64
      %litoff_3 = arith.addi %litoff_2, %t2 : i64
      scf.yield %litoff_3 : i64
    }
    %f_1:2 = scf.for %k_2 = %a to %b step %c1 iter_args(%nlit_1 = %c0, %mtot_1 = %c0) -> (i64, i64) : i64 {
      %t3 = arith.muli %c3, %k_2 : i64
      %t4 = func.call @ld32(%seq_1, %t3) : (!llvm.ptr, i64) -> i64
      %nlit_2 = arith.addi %nlit_1, %t4 : i64
      %t5 = arith.muli %c3, %k_2 : i64
      %t6 = arith.addi %t5, %c1 : i64
      %t7 = func.call @ld32(%seq_1, %t6) : (!llvm.ptr, i64) -> i64
      %mtot_2 = arith.addi %mtot_1, %t7 : i64
      scf.yield %nlit_2, %mtot_2 : i64, i64
    }
    %t8 = arith.cmpi eq, %b, %nseq : i64
    %nlit_3 = scf.if %t8 -> (i64) {
      %nlit_4 = arith.addi %f_1#0, %ntail : i64
      scf.yield %nlit_4 : i64
    } else {
      scf.yield %f_1#0 : i64
    }
    %t9 = arith.addi %nlit_3, %f_1#1 : i64
    return %litoff_1, %nlit_3, %t9 : i64, i64, i64
  }

  // Size of sequences [a, b) as their own block (trial encoding with the
  // block-start tables and the history reached at a), header included.
  func.func private @est_part(%cc: !llvm.ptr, %a: i64, %b: i64, %nseq: i64, %ntail: i64) -> i64 {
    %false = arith.constant false
    %c0 = arith.constant 0 : i64
    %es_size = layout.size @zstd_es
    %c8 = arith.constant 8 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c2 = arith.constant 2 : i64
    %true = arith.constant true
    %part_range_1:3 = func.call @part_range(%cc, %a, %b, %nseq, %ntail) : (!llvm.ptr, i64, i64, i64, i64) -> (i64, i64, i64)
    %es3_1 = layout.load %cc, @zstd_cctx::@es3 : !llvm.ptr -> !llvm.ptr
    %t1 = layout.load %cc, @zstd_cctx::@es : !llvm.ptr -> !llvm.ptr
    %t2 = llvm.call @memcpy(%es3_1, %t1, %es_size) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %seq_1 = layout.load %cc, @zstd_cctx::@seq : !llvm.ptr -> !llvm.ptr
    %rep_1 = layout.addr %es3_1, @zstd_es::@rep : !llvm.ptr
    %r0 = func.call @ld64(%rep_1, %c0) : (!llvm.ptr, i64) -> i64
    %r1 = func.call @ld64(%rep_1, %c1) : (!llvm.ptr, i64) -> i64
    %r2 = func.call @ld64(%rep_1, %c2) : (!llvm.ptr, i64) -> i64
    %history:3 = scf.for %k_1 = %c0 to %a step %c1 iter_args(%a0 = %r0, %a1 = %r1, %a2 = %r2) -> (i64, i64, i64) : i64 {
      %t4 = arith.muli %c3, %k_1 : i64
      %t5 = func.call @ld32(%seq_1, %t4) : (!llvm.ptr, i64) -> i64
      %t6 = arith.muli %c3, %k_1 : i64
      %t7 = arith.addi %t6, %c2 : i64
      %t8 = func.call @ld32(%seq_1, %t7) : (!llvm.ptr, i64) -> i64
      %value:3 = func.call @offval(%a0, %a1, %a2, %t5, %t8) : (i64, i64, i64, i64, i64) -> (i64, i64, i64)
      scf.yield %t8, %value#1, %value#2 : i64, i64, i64
    }
    func.call @st64(%rep_1, %c0, %history#0) : (!llvm.ptr, i64, i64) -> ()
    func.call @st64(%rep_1, %c1, %history#1) : (!llvm.ptr, i64, i64) -> ()
    func.call @st64(%rep_1, %c2, %history#2) : (!llvm.ptr, i64, i64) -> ()
    %out_1 = layout.load %cc, @zstd_cctx::@out : !llvm.ptr -> !llvm.ptr
    %t10 = arith.subi %b, %a : i64
    %t11 = layout.load %cc, @zstd_cctx::@lit : !llvm.ptr -> !llvm.ptr
    %t12 = llvm.getelementptr %t11[%part_range_1#0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %t13 = layout.load %cc, @zstd_cctx::@outcap : !llvm.ptr -> i64
    %c_1 = func.call @encode_body(%cc, %es3_1, %a, %t10, %t12, %part_range_1#1, %out_1, %t13) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %t14 = arith.cmpi sle, %c_1, %c0 : i64
    %t15 = arith.cmpi sge, %c_1, %part_range_1#2 : i64
    %t16 = arith.ori %t14, %t15 : i1
    %if_1:2 = scf.if %t16 -> (i64, i1) {
      %rv0_1 = arith.addi %part_range_1#2, %c3 : i64
      scf.yield %rv0_1, %true : i64, i1
    } else {
      scf.yield %c0, %false : i64, i1
    }
    %t17 = arith.xori %if_1#1, %true : i1
    %if_2:2 = scf.if %t17 -> (i64, i1) {
      %rv0_2 = arith.addi %c_1, %c3 : i64
      scf.yield %rv0_2, %true : i64, i1
    } else {
      scf.yield %if_1#0, %if_1#1 : i64, i1
    }
    return %if_2#0 : i64
  }

  // ZSTD_deriveBlockSplitsHelper: split at the midpoint while the halves
  // are smaller than the whole.
  func.func private @split_rec(%cc: !llvm.ptr, %a: i64, %b: i64, %nseq: i64, %ntail: i64) {
    %false = arith.constant false
    %MIN_SEQ_SPLIT = arith.constant 300 : i64
    %true = arith.constant true
    %SPLIT_MAX = arith.constant 196 : i64
    %c2 = arith.constant 2 : i64
    %c1 = arith.constant 1 : i64
    %t1 = arith.subi %b, %a : i64
    %t2 = arith.cmpi slt, %t1, %MIN_SEQ_SPLIT : i64
    %t3 = scf.if %t2 -> (i1) {
      scf.yield %true : i1
    } else {
      %t4 = layout.load %cc, @zstd_cctx::@nsplits : !llvm.ptr -> i64
      %t5 = arith.cmpi sge, %t4, %SPLIT_MAX : i64
      scf.yield %t5 : i1
    }
    %ret_1 = scf.if %t3 -> (i1) {
      scf.yield %true : i1
    } else {
      scf.yield %false : i1
    }
    %t6 = arith.xori %ret_1, %true : i1
    scf.if %t6 {
      %t7 = arith.addi %a, %b : i64
      %mid_1 = arith.divui %t7, %c2 : i64
      %whole_1 = func.call @est_part(%cc, %a, %b, %nseq, %ntail) : (!llvm.ptr, i64, i64, i64, i64) -> i64
      %first_1 = func.call @est_part(%cc, %a, %mid_1, %nseq, %ntail) : (!llvm.ptr, i64, i64, i64, i64) -> i64
      %second_1 = func.call @est_part(%cc, %mid_1, %b, %nseq, %ntail) : (!llvm.ptr, i64, i64, i64, i64) -> i64
      %t8 = arith.addi %first_1, %second_1 : i64
      %t9 = arith.cmpi slt, %t8, %whole_1 : i64
      scf.if %t9 {
        func.call @split_rec(%cc, %a, %mid_1, %nseq, %ntail) : (!llvm.ptr, i64, i64, i64, i64) -> ()
        %ns_1 = layout.load %cc, @zstd_cctx::@nsplits : !llvm.ptr -> i64
        %t10 = layout.load %cc, @zstd_cctx::@splits : !llvm.ptr -> !llvm.ptr
        func.call @st32(%t10, %ns_1, %mid_1) : (!llvm.ptr, i64, i64) -> ()
        %t11 = arith.addi %ns_1, %c1 : i64
        layout.store %t11, %cc, @zstd_cctx::@nsplits : i64, !llvm.ptr
        func.call @split_rec(%cc, %mid_1, %b, %nseq, %ntail) : (!llvm.ptr, i64, i64, i64, i64) -> ()
      }
    }
    return
  }

  // ZSTD_compressBlock_internal for src[pos, pos + bs); new op or -1.
  func.func private @compress_block(%cc: !llvm.ptr, %dst: !llvm.ptr, %cap: i64, %op: i64, %pos: i64, %bs: i64, %last: i64) -> i64 {
    %false = arith.constant false
    %c0 = arith.constant 0 : i64
    %c7 = arith.constant 7 : i64
    %true = arith.constant true
    %c3 = arith.constant 3 : i64
    %c1 = arith.constant 1 : i64
    %S_BTOPT = arith.constant 7 : i64
    %c17 = arith.constant 17 : i64
    %c4 = arith.constant 4 : i64
    %src_1 = layout.load %cc, @zstd_cctx::@src : !llvm.ptr -> !llvm.ptr
    %t1 = arith.cmpi slt, %bs, %c7 : i64
    %if_1:2 = scf.if %t1 -> (i64, i1) {
      %rv0_1 = func.call @emit_stored(%cc, %dst, %cap, %op, %pos, %bs, %last) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
      scf.yield %rv0_1, %true : i64, i1
    } else {
      scf.yield %c0, %false : i64, i1
    }
    %t2 = arith.xori %if_1#1, %true : i1
    %if_2:3 = scf.if %t2 -> (i64, i64, i1) {
      layout.store %c0, %cc, @zstd_cctx::@nseq : i64, !llvm.ptr
      layout.store %c0, %cc, @zstd_cctx::@nlit : i64, !llvm.ptr
      %es_1 = layout.load %cc, @zstd_cctx::@es : !llvm.ptr -> !llvm.ptr
      scf.for %k_1 = %c0 to %c3 step %c1 : i64 {
        %t5 = layout.load %es_1, @zstd_es::@rep[%k_1] : !llvm.ptr -> i64
        layout.store %t5, %cc, @zstd_cctx::@rep[%k_1] : i64, !llvm.ptr
      }
      %t6 = arith.addi %pos, %c1 : i64
      %t7 = arith.addi %pos, %bs : i64
      %t8 = arith.addi %t7, %c1 : i64
      %anchor_1 = llvm.call @zstd_mf_block(%cc, %t6, %t8) : (!llvm.ptr, i64, i64) -> i64
      %t9 = arith.addi %pos, %bs : i64
      %t10 = arith.addi %t9, %c1 : i64
      %ntail_1 = arith.subi %t10, %anchor_1 : i64
      %nl_1 = layout.load %cc, @zstd_cctx::@nlit : !llvm.ptr -> i64
      %t11 = layout.load %cc, @zstd_cctx::@lit : !llvm.ptr -> !llvm.ptr
      %t12 = llvm.getelementptr %t11[%nl_1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %t13 = arith.subi %anchor_1, %c1 : i64
      %t14 = llvm.getelementptr %src_1[%t13] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %nseq_1 = layout.load %cc, @zstd_cctx::@nseq : !llvm.ptr -> i64
      %has_sequences = arith.cmpi ne, %nseq_1, %c0 : i64
      %has_tail = arith.cmpi ne, %ntail_1, %c0 : i64
      %append = arith.andi %has_sequences, %has_tail : i1
      scf.if %append {
        %t15 = llvm.call @memcpy(%t12, %t14, %ntail_1) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      }
      %t16 = arith.addi %nl_1, %ntail_1 : i64
      layout.store %c0, %cc, @zstd_cctx::@nsplits : i64, !llvm.ptr
      %t17 = layout.load %cc, @zstd_cctx::@strat : !llvm.ptr -> i64
      %t18 = arith.cmpi sge, %t17, %S_BTOPT : i64
      %t19 = scf.if %t18 -> (i1) {
        %t20 = layout.load %cc, @zstd_cctx::@wlog : !llvm.ptr -> i64
        %t21 = arith.cmpi sge, %t20, %c17 : i64
        scf.yield %t21 : i1
      } else {
        scf.yield %false : i1
      }
      %t22 = arith.cmpi sgt, %nseq_1, %c4 : i64
      %t23 = arith.andi %t19, %t22 : i1
      scf.if %t23 {
        func.call @split_rec(%cc, %c0, %nseq_1, %nseq_1, %ntail_1) : (!llvm.ptr, i64, i64, i64, i64) -> ()
      }
      %nsp_1 = layout.load %cc, @zstd_cctx::@nsplits : !llvm.ptr -> i64
      %splits_1 = layout.load %cc, @zstd_cctx::@splits : !llvm.ptr -> !llvm.ptr
      func.call @st32(%splits_1, %nsp_1, %nseq_1) : (!llvm.ptr, i64, i64) -> ()
      %t24 = arith.addi %nsp_1, %c1 : i64
      %f_1:3 = scf.for %k_2 = %c0 to %t24 step %c1 iter_args(%op_1 = %op, %spos_1 = %pos, %a_1 = %c0) -> (i64, i64, i64) : i64 {
        %b_1 = func.call @ld32(%splits_1, %k_2) : (!llvm.ptr, i64) -> i64
        %whole = arith.cmpi eq, %nsp_1, %c0 : i64
        %part_range_1:3 = scf.if %whole -> (i64, i64, i64) {
          scf.yield %c0, %t16, %bs : i64, i64, i64
        } else {
          %part:3 = func.call @part_range(%cc, %a_1, %b_1, %nseq_1, %ntail_1) : (!llvm.ptr, i64, i64, i64, i64) -> (i64, i64, i64)
          scf.yield %part#0, %part#1, %part#2 : i64, i64, i64
        }
        %t25 = arith.cmpi eq, %k_2, %nsp_1 : i64
        %lastp_1 = arith.select %t25, %last, %c0 : i64
        %t26 = arith.subi %b_1, %a_1 : i64
        %op_2 = func.call @emit_part(%cc, %dst, %cap, %op_1, %a_1, %t26, %part_range_1#0, %part_range_1#1, %spos_1, %part_range_1#2, %lastp_1) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> i64
        %spos_2 = arith.addi %spos_1, %part_range_1#2 : i64
        scf.yield %op_2, %spos_2, %b_1 : i64, i64, i64
      }
      scf.yield %f_1#0, %f_1#0, %true : i64, i64, i1
    } else {
      scf.yield %op, %if_1#0, %if_1#1 : i64, i64, i1
    }
    return %if_2#1 : i64
  }

  // ZSTD_getCParams + ZSTD_adjustCParams_internal for a known source size.
  func.func private @set_params(%cc: !llvm.ptr, %level: i64, %n: i64) {
    %c262144 = arith.constant 262144 : i64
    %c131072 = arith.constant 131072 : i64
    %c16384 = arith.constant 16384 : i64
    %c23 = arith.constant 23 : i64
    %c7 = arith.constant 7 : i64
    %CLEVELS_addr = llvm.mlir.addressof @CLEVELS : !llvm.ptr
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c6 = arith.constant 6 : i64
    %c30 = arith.constant 30 : i64
    %c64 = arith.constant 64 : i64
    %S_BTLAZY2 = arith.constant 6 : i64
    %c10 = arith.constant 10 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c0 = arith.constant 0 : i64
    %S_BTOPT = arith.constant 7 : i64
    %false = arith.constant false
    %c17 = arith.constant 17 : i64
    %t1 = arith.cmpi sle, %n, %c262144 : i64
    %t2 = arith.extui %t1 : i1 to i64
    %t3 = arith.cmpi sle, %n, %c131072 : i64
    %t4 = arith.extui %t3 : i1 to i64
    %t5 = arith.addi %t2, %t4 : i64
    %t6 = arith.cmpi sle, %n, %c16384 : i64
    %t7 = arith.extui %t6 : i1 to i64
    %tier_1 = arith.addi %t5, %t7 : i64
    %t8 = arith.muli %tier_1, %c23 : i64
    %t9 = arith.addi %t8, %level : i64
    %row_1 = arith.muli %t9, %c7 : i64
    %wlog_1 = func.call @ld16(%CLEVELS_addr, %row_1) : (!llvm.ptr, i64) -> i64
    %t10 = arith.addi %row_1, %c1 : i64
    %clog_1 = func.call @ld16(%CLEVELS_addr, %t10) : (!llvm.ptr, i64) -> i64
    %t11 = arith.addi %row_1, %c2 : i64
    %hlog_1 = func.call @ld16(%CLEVELS_addr, %t11) : (!llvm.ptr, i64) -> i64
    %t12 = arith.addi %row_1, %c6 : i64
    %strat_1 = func.call @ld16(%CLEVELS_addr, %t12) : (!llvm.ptr, i64) -> i64
    %t13 = arith.shli %c1, %c30 : i64
    %t14 = arith.cmpi sle, %n, %t13 : i64
    %wlog_2 = scf.if %t14 -> (i64) {
      %t15 = arith.cmpi slt, %n, %c64 : i64
      %srclog_1 = scf.if %t15 -> (i64) {
        scf.yield %c6 : i64
      } else {
        %t16 = arith.subi %n, %c1 : i64
        %t17 = func.call @highbit(%t16) : (i64) -> i64
        %t18 = arith.addi %t17, %c1 : i64
        scf.yield %t18 : i64
      }
      %t19 = arith.cmpi sgt, %wlog_1, %srclog_1 : i64
      %wlog_3 = scf.if %t19 -> (i64) {
        scf.yield %srclog_1 : i64
      } else {
        scf.yield %wlog_1 : i64
      }
      scf.yield %wlog_3 : i64
    } else {
      scf.yield %wlog_1 : i64
    }
    %t20 = arith.addi %wlog_2, %c1 : i64
    %t21 = arith.cmpi sgt, %hlog_1, %t20 : i64
    %hlog_2 = scf.if %t21 -> (i64) {
      %hlog_3 = arith.addi %wlog_2, %c1 : i64
      scf.yield %hlog_3 : i64
    } else {
      scf.yield %hlog_1 : i64
    }
    %t22 = arith.cmpi sge, %strat_1, %S_BTLAZY2 : i64
    %t23 = arith.extui %t22 : i1 to i64
    %cyc_1 = arith.subi %clog_1, %t23 : i64
    %t24 = arith.cmpi sgt, %cyc_1, %wlog_2 : i64
    %clog_2 = scf.if %t24 -> (i64) {
      %t25 = arith.subi %cyc_1, %wlog_2 : i64
      %clog_3 = arith.subi %clog_1, %t25 : i64
      scf.yield %clog_3 : i64
    } else {
      scf.yield %clog_1 : i64
    }
    %wlog_4 = arith.maxsi %wlog_2, %c10 : i64
    layout.store %strat_1, %cc, @zstd_cctx::@strat : i64, !llvm.ptr
    layout.store %wlog_4, %cc, @zstd_cctx::@wlog : i64, !llvm.ptr
    layout.store %clog_2, %cc, @zstd_cctx::@clog : i64, !llvm.ptr
    layout.store %hlog_2, %cc, @zstd_cctx::@hlog : i64, !llvm.ptr
    %t26 = arith.addi %row_1, %c3 : i64
    %t27 = func.call @ld16(%CLEVELS_addr, %t26) : (!llvm.ptr, i64) -> i64
    layout.store %t27, %cc, @zstd_cctx::@slog : i64, !llvm.ptr
    %t28 = arith.addi %row_1, %c4 : i64
    %t29 = func.call @ld16(%CLEVELS_addr, %t28) : (!llvm.ptr, i64) -> i64
    layout.store %t29, %cc, @zstd_cctx::@mml : i64, !llvm.ptr
    %t30 = arith.addi %row_1, %c5 : i64
    %t31 = func.call @ld16(%CLEVELS_addr, %t30) : (!llvm.ptr, i64) -> i64
    layout.store %t31, %cc, @zstd_cctx::@tlen : i64, !llvm.ptr
    %t32 = arith.cmpi sge, %strat_1, %S_BTOPT : i64
    %t33 = scf.if %t32 -> (i1) {
      %t34 = arith.addi %row_1, %c4 : i64
      %t35 = func.call @ld16(%CLEVELS_addr, %t34) : (!llvm.ptr, i64) -> i64
      %t36 = arith.cmpi eq, %t35, %c3 : i64
      scf.yield %t36 : i1
    } else {
      scf.yield %false : i1
    }
    %hl3_1 = scf.if %t33 -> (i64) {
      %hl3_2 = arith.minsi %c17, %wlog_4 : i64
      scf.yield %hl3_2 : i64
    } else {
      scf.yield %c0 : i64
    }
    layout.store %hl3_1, %cc, @zstd_cctx::@hlog3 : i64, !llvm.ptr
    return
  }

  // Carves nbytes (64-byte aligned) from the workspace into the pointer
  // field at slot, zeroed when asked.  While @ws_base is null nothing is
  // carved: only @ws_pos advances (the measuring pass of alloc_all).
  func.func private @carve(%cc: !llvm.ptr, %slot: !llvm.ptr, %nbytes: i64, %zero: i1) {
    %c63 = arith.constant 63 : i64
    %cm64 = arith.constant -64 : i64
    %z8 = arith.constant 0 : i8
    %null = llvm.mlir.zero : !llvm.ptr
    %base = layout.load %cc, @zstd_cctx::@ws_base : !llvm.ptr -> !llvm.ptr
    %pos = layout.load %cc, @zstd_cctx::@ws_pos : !llvm.ptr -> i64
    %r0 = arith.addi %nbytes, %c63 : i64
    %sz = arith.andi %r0, %cm64 : i64
    %npos = arith.addi %pos, %sz : i64
    layout.store %npos, %cc, @zstd_cctx::@ws_pos : i64, !llvm.ptr
    %measuring = llvm.icmp "eq" %base, %null : !llvm.ptr
    %p = scf.if %measuring -> (!llvm.ptr) {
      scf.yield %null : !llvm.ptr
    } else {
      %q = llvm.getelementptr %base[%pos] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      scf.if %zero {
        %m = llvm.call @memset(%q, %z8, %nbytes) : (!llvm.ptr, i8, i64) -> !llvm.ptr
      }
      scf.yield %q : !llvm.ptr
    }
    llvm.store %p, %slot : !llvm.ptr, !llvm.ptr
    return
  }

  // Tables and buffers sized by the parameters and min(n, 128 KiB), carved
  // from the workspace (or measured, see carve); returns their bytes.
  func.func private @alloc_all(%cc: !llvm.ptr, %n: i64) -> i64 {
    %BLOCK_MAX = arith.constant 131072 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c12 = arith.constant 12 : i64
    %c16 = arith.constant 16 : i64
    %c128 = arith.constant 128 : i64
    %c512 = arith.constant 512 : i64
    %true = arith.constant true
    %false = arith.constant false
    %S_FAST = arith.constant 1 : i64
    %S_BTOPT = arith.constant 7 : i64
    %OPT_ENTRIES = arith.constant 4104 : i64
    %O_WORDS = arith.constant 8 : i64
    %OPT_NUM = arith.constant 4096 : i64
    %STATS_WORDS = arith.constant 377 : i64
    %OUT_SLACK = arith.constant 1024 : i64
    %FSETMP_BYTES = arith.constant 1024 : i64
    %SPLIT_MAX = arith.constant 196 : i64
    %es_size = layout.size @zstd_es
    %ct_size = layout.size @zstd_ct
    %huf_size = layout.size @zstd_huf_ws
    %start = layout.load %cc, @zstd_cctx::@ws_pos : !llvm.ptr -> i64
    %strat = layout.load %cc, @zstd_cctx::@strat : !llvm.ptr -> i64
    %bsz = arith.minsi %n, %BLOCK_MAX : i64
    %t1 = arith.divui %bsz, %c3 : i64
    %maxseq = arith.addi %t1, %c16 : i64
    // Match finder: hash table, chain table (not for fast), hash3.
    %hlog = layout.load %cc, @zstd_cctx::@hlog : !llvm.ptr -> i64
    %c65536 = arith.constant 65536 : i64
    %S_DFAST = arith.constant 2 : i64
    %total = layout.load %cc, @zstd_cctx::@len : !llvm.ptr -> i64
    %small = arith.cmpi ule, %total, %c65536 : i64
    %fast = arith.cmpi ule, %strat, %S_DFAST : i64
    %narrow = arith.andi %small, %fast : i1
    %width = arith.select %narrow, %c2, %c4 : i64
    %hbytes = arith.shli %width, %hlog : i64
    %hash_slot = layout.addr %cc, @zstd_cctx::@hash : !llvm.ptr
    func.call @carve(%cc, %hash_slot, %hbytes, %true) : (!llvm.ptr, !llvm.ptr, i64, i1) -> ()
    %chained = arith.cmpi ne, %strat, %S_FAST : i64
    scf.if %chained {
      %clog = layout.load %cc, @zstd_cctx::@clog : !llvm.ptr -> i64
      %cb0 = arith.shli %width, %clog : i64
      %cbytes = arith.addi %cb0, %c8 : i64
      %chain_slot = layout.addr %cc, @zstd_cctx::@chain : !llvm.ptr
      func.call @carve(%cc, %chain_slot, %cbytes, %true) : (!llvm.ptr, !llvm.ptr, i64, i1) -> ()
    }
    %hlog3 = layout.load %cc, @zstd_cctx::@hlog3 : !llvm.ptr -> i64
    %c0 = arith.constant 0 : i64
    %has3 = arith.cmpi ne, %hlog3, %c0 : i64
    scf.if %has3 {
      %h3bytes = arith.shli %c4, %hlog3 : i64
      %hash3_slot = layout.addr %cc, @zstd_cctx::@hash3 : !llvm.ptr
      func.call @carve(%cc, %hash3_slot, %h3bytes, %true) : (!llvm.ptr, !llvm.ptr, i64, i1) -> ()
    }
    // Sequence store and literals of one block.
    %seqb = arith.muli %c12, %maxseq : i64
    %seq_slot = layout.addr %cc, @zstd_cctx::@seq : !llvm.ptr
    func.call @carve(%cc, %seq_slot, %seqb, %false) : (!llvm.ptr, !llvm.ptr, i64, i1) -> ()
    %litb = arith.addi %bsz, %c16 : i64
    %lit_slot = layout.addr %cc, @zstd_cctx::@lit : !llvm.ptr
    func.call @carve(%cc, %lit_slot, %litb, %false) : (!llvm.ptr, !llvm.ptr, i64, i1) -> ()
    // Optimal parser (btopt and up).
    %opt = arith.cmpi sge, %strat, %S_BTOPT : i64
    scf.if %opt {
      %o1 = arith.muli %OPT_ENTRIES, %O_WORDS : i64
      %optb = arith.muli %o1, %c4 : i64
      %opt_slot = layout.addr %cc, @zstd_cctx::@opt : !llvm.ptr
      func.call @carve(%cc, %opt_slot, %optb, %true) : (!llvm.ptr, !llvm.ptr, i64, i1) -> ()
      %m1 = arith.addi %OPT_NUM, %c8 : i64
      %mb = arith.muli %m1, %c8 : i64
      %matches_slot = layout.addr %cc, @zstd_cctx::@matches : !llvm.ptr
      func.call @carve(%cc, %matches_slot, %mb, %false) : (!llvm.ptr, !llvm.ptr, i64, i1) -> ()
      %sb = arith.muli %STATS_WORDS, %c4 : i64
      %stats_slot = layout.addr %cc, @zstd_cctx::@stats : !llvm.ptr
      func.call @carve(%cc, %stats_slot, %sb, %true) : (!llvm.ptr, !llvm.ptr, i64, i1) -> ()
    }
    // Entropy stage.
    %es_slot = layout.addr %cc, @zstd_cctx::@es : !llvm.ptr
    func.call @carve(%cc, %es_slot, %es_size, %true) : (!llvm.ptr, !llvm.ptr, i64, i1) -> ()
    %es2_slot = layout.addr %cc, @zstd_cctx::@es2 : !llvm.ptr
    func.call @carve(%cc, %es2_slot, %es_size, %false) : (!llvm.ptr, !llvm.ptr, i64, i1) -> ()
    %es3_slot = layout.addr %cc, @zstd_cctx::@es3 : !llvm.ptr
    func.call @carve(%cc, %es3_slot, %es_size, %false) : (!llvm.ptr, !llvm.ptr, i64, i1) -> ()
    %outb = arith.addi %bsz, %OUT_SLACK : i64
    %padded = arith.addi %outb, %c16 : i64
    %out_slot = layout.addr %cc, @zstd_cctx::@out : !llvm.ptr
    func.call @carve(%cc, %out_slot, %padded, %false) : (!llvm.ptr, !llvm.ptr, i64, i1) -> ()
    layout.store %outb, %cc, @zstd_cctx::@outcap : i64, !llvm.ptr
    %codesb = arith.muli %c3, %maxseq : i64
    %codes_slot = layout.addr %cc, @zstd_cctx::@codes : !llvm.ptr
    func.call @carve(%cc, %codes_slot, %codesb, %false) : (!llvm.ptr, !llvm.ptr, i64, i1) -> ()
    %valsb = arith.muli %c12, %maxseq : i64
    %vals_slot = layout.addr %cc, @zstd_cctx::@vals : !llvm.ptr
    func.call @carve(%cc, %vals_slot, %valsb, %false) : (!llvm.ptr, !llvm.ptr, i64, i1) -> ()
    %ctb = arith.muli %c4, %ct_size : i64
    %ct_slot = layout.addr %cc, @zstd_cctx::@ct : !llvm.ptr
    func.call @carve(%cc, %ct_slot, %ctb, %true) : (!llvm.ptr, !llvm.ptr, i64, i1) -> ()
    %countb = arith.muli %c512, %c4 : i64
    %count_slot = layout.addr %cc, @zstd_cctx::@count : !llvm.ptr
    func.call @carve(%cc, %count_slot, %countb, %false) : (!llvm.ptr, !llvm.ptr, i64, i1) -> ()
    %norm_slot = layout.addr %cc, @zstd_cctx::@norm : !llvm.ptr
    func.call @carve(%cc, %norm_slot, %c128, %false) : (!llvm.ptr, !llvm.ptr, i64, i1) -> ()
    %fsetmp_slot = layout.addr %cc, @zstd_cctx::@fsetmp : !llvm.ptr
    func.call @carve(%cc, %fsetmp_slot, %FSETMP_BYTES, %false) : (!llvm.ptr, !llvm.ptr, i64, i1) -> ()
    %huf_slot = layout.addr %cc, @zstd_cctx::@huf : !llvm.ptr
    func.call @carve(%cc, %huf_slot, %huf_size, %true) : (!llvm.ptr, !llvm.ptr, i64, i1) -> ()
    %sp1 = arith.addi %SPLIT_MAX, %c2 : i64
    %spb = arith.muli %sp1, %c4 : i64
    %splits_slot = layout.addr %cc, @zstd_cctx::@splits : !llvm.ptr
    func.call @carve(%cc, %splits_slot, %spb, %false) : (!llvm.ptr, !llvm.ptr, i64, i1) -> ()
    %end = layout.load %cc, @zstd_cctx::@ws_pos : !llvm.ptr -> i64
    %used = arith.subi %end, %start : i64
    return %used : i64
  }

  // Magic, Frame_Header_Descriptor (FCS flag, Single_Segment, Checksum,
  // Dictionary_ID flag), Dictionary_ID in the fewest of 0/1/2/4 bytes (0:
  // none) and Frame_Content_Size (RFC 8878 3.1.1.1); bytes written or -1.
  func.func private @frame_header(%dst: !llvm.ptr, %cap: i64, %n: i64, %did: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c256 = arith.constant 256 : i64
    %c65536 = arith.constant 65536 : i64
    %c65792 = arith.constant 65792 : i64
    %c4294967295 = arith.constant 4294967295 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c5 = arith.constant 5 : i64
    %cm1 = arith.constant -1 : i64
    %c4247762216 = arith.constant 4247762216 : i64
    %c6 = arith.constant 6 : i64
    %t1 = arith.cmpi sge, %n, %c256 : i64
    %t2 = arith.extui %t1 : i1 to i64
    %t3 = arith.cmpi sge, %n, %c65792 : i64
    %t4 = arith.extui %t3 : i1 to i64
    %t5 = arith.addi %t2, %t4 : i64
    %t6 = arith.cmpi sge, %n, %c4294967295 : i64
    %t7 = arith.extui %t6 : i1 to i64
    %fcs_1 = arith.addi %t5, %t7 : i64
    %t8 = arith.cmpi eq, %fcs_1, %c0 : i64
    %t9 = arith.cmpi eq, %fcs_1, %c1 : i64
    %t10 = arith.cmpi eq, %fcs_1, %c2 : i64
    %t11 = arith.select %t10, %c4, %c8 : i64
    %t12 = arith.select %t9, %c2, %t11 : i64
    %fsz_1 = arith.select %t8, %c1, %t12 : i64
    %d1 = arith.cmpi ugt, %did, %c0 : i64
    %d1i = arith.extui %d1 : i1 to i64
    %d2 = arith.cmpi uge, %did, %c256 : i64
    %d2i = arith.extui %d2 : i1 to i64
    %d3 = arith.cmpi uge, %did, %c65536 : i64
    %d3i = arith.extui %d3 : i1 to i64
    %d12 = arith.addi %d1i, %d2i : i64
    %dfl_1 = arith.addi %d12, %d3i : i64
    %dfour = arith.cmpi eq, %dfl_1, %c3 : i64
    %dsz_1 = arith.select %dfour, %c4, %dfl_1 : i64
    %fpos_1 = arith.addi %c5, %dsz_1 : i64
    %hlen_1 = arith.addi %fpos_1, %fsz_1 : i64
    %t14 = arith.cmpi sgt, %hlen_1, %cap : i64
    %r_1 = scf.if %t14 -> (i64) {
      scf.yield %cm1 : i64
    } else {
      func.call @wr32(%dst, %c0, %c4247762216) : (!llvm.ptr, i64, i64) -> ()
      %t16 = arith.shli %fcs_1, %c6 : i64
      %t17 = arith.shli %c1, %c5 : i64
      %t18 = arith.addi %t16, %t17 : i64
      %t19 = arith.shli %c1, %c2 : i64
      %t20 = arith.addi %t18, %t19 : i64
      %t20d = arith.addi %t20, %dfl_1 : i64
      func.call @st8(%dst, %c4, %t20d) : (!llvm.ptr, i64, i64) -> ()
      %dl1 = arith.cmpi eq, %dsz_1, %c1 : i64
      %dl2 = arith.cmpi eq, %dsz_1, %c2 : i64
      %dl4 = arith.cmpi eq, %dsz_1, %c4 : i64
      scf.if %dl1 {
        func.call @st8(%dst, %c5, %did) : (!llvm.ptr, i64, i64) -> ()
      }
      scf.if %dl2 {
        func.call @wr16(%dst, %c5, %did) : (!llvm.ptr, i64, i64) -> ()
      }
      scf.if %dl4 {
        func.call @wr32(%dst, %c5, %did) : (!llvm.ptr, i64, i64) -> ()
      }
      %t21 = arith.cmpi eq, %fcs_1, %c0 : i64
      scf.if %t21 {
        func.call @st8(%dst, %fpos_1, %n) : (!llvm.ptr, i64, i64) -> ()
      } else {
        %t22 = arith.cmpi eq, %fcs_1, %c1 : i64
        scf.if %t22 {
          %t23 = arith.subi %n, %c256 : i64
          func.call @wr16(%dst, %fpos_1, %t23) : (!llvm.ptr, i64, i64) -> ()
        } else {
          %t24 = arith.cmpi eq, %fcs_1, %c2 : i64
          scf.if %t24 {
            func.call @wr32(%dst, %fpos_1, %n) : (!llvm.ptr, i64, i64) -> ()
          } else {
            func.call @wr64(%dst, %fpos_1, %n) : (!llvm.ptr, i64, i64) -> ()
          }
        }
      }
      scf.yield %hlen_1 : i64
    }
    return %r_1 : i64
  }

  // One frame for src[0, n), whose bytes sit at cc's src[pfx, pfx + n) after
  // pfx bytes of dictionary content; did is the header's Dictionary_ID.
  func.func private @encode_frame(%cc: !llvm.ptr, %dst: !llvm.ptr, %cap: i64, %src: !llvm.ptr, %n: i64, %pfx: i64, %did: i64) -> i64 {
    %false = arith.constant false
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %BLOCK_MAX = arith.constant 131072 : i64
    %c4 = arith.constant 4 : i64
    %cm1 = arith.constant -1 : i64
    %true = arith.constant true
    %op_1 = func.call @frame_header(%dst, %cap, %n, %did) : (!llvm.ptr, i64, i64, i64) -> i64
    %t1 = arith.cmpi eq, %n, %c0 : i64
    %op_2 = scf.if %t1 -> (i64) {
      %op_3 = func.call @put_block(%dst, %cap, %op_1, %c1, %src, %c0) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
      scf.yield %op_3 : i64
    } else {
      scf.yield %op_1 : i64
    }
    %w_1:2 = scf.while (%op_4 = %op_2, %pos_1 = %c0) : (i64, i64) -> (i64, i64) {
      %t2 = arith.cmpi slt, %pos_1, %n : i64
      %t3 = arith.cmpi sge, %op_4, %c0 : i64
      %t4 = arith.andi %t2, %t3 : i1
      scf.condition(%t4) %op_4, %pos_1 : i64, i64
    } do {
    ^bb0(%op_5: i64, %pos_2: i64):
      %t5 = arith.subi %n, %pos_2 : i64
      %bs_1 = arith.minsi %BLOCK_MAX, %t5 : i64
      %t6 = arith.addi %pos_2, %bs_1 : i64
      %t7 = arith.cmpi eq, %t6, %n : i64
      %t8 = arith.extui %t7 : i1 to i64
      %at_1 = arith.addi %pfx, %pos_2 : i64
      %op_6 = func.call @compress_block(%cc, %dst, %cap, %op_5, %at_1, %bs_1, %t8) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
      %pos_3 = arith.addi %pos_2, %bs_1 : i64
      scf.yield %op_6, %pos_3 : i64, i64
    }
    %t9 = arith.cmpi slt, %w_1#0, %c0 : i64
    %t10 = arith.addi %w_1#0, %c4 : i64
    %t11 = arith.cmpi sgt, %t10, %cap : i64
    %t12 = arith.ori %t9, %t11 : i1
    %if_1:2 = scf.if %t12 -> (i64, i1) {
      scf.yield %cm1, %true : i64, i1
    } else {
      scf.yield %c0, %false : i64, i1
    }
    %t13 = arith.xori %if_1#1, %true : i1
    %if_2:2 = scf.if %t13 -> (i64, i1) {
      %t14 = llvm.call @xxh64(%src, %n, %c0) : (!llvm.ptr, i64, i64) -> i64
      func.call @wr32(%dst, %w_1#0, %t14) : (!llvm.ptr, i64, i64) -> ()
      %rv0_2 = arith.addi %w_1#0, %c4 : i64
      scf.yield %rv0_2, %true : i64, i1
    } else {
      scf.yield %if_1#0, %if_1#1 : i64, i1
    }
    return %if_2#0 : i64
  }

  // Compress src[0, n) at level 1..22 into one Zstandard frame, with the
  // dictionary dict[0, dlen) when dlen > 0.  The dictionary content and src
  // are copied into one buffer so match positions span both; the content's
  // positions are indexed before the first block.
  func.func private @encode(%dst: !llvm.ptr, %cap: i64, %src: !llvm.ptr, %n: i64, %level: i64, %dict: !llvm.ptr, %dlen: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c22 = arith.constant 22 : i64
    %cm1 = arith.constant -1 : i64
    %cm7 = arith.constant -7 : i64
    %cm10 = arith.constant -10 : i64
    %MAX_INPUT = arith.constant 4294967040 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %reps = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
    %t1 = arith.cmpi slt, %level, %c1 : i64
    %t2 = arith.cmpi sgt, %level, %c22 : i64
    %t3 = arith.ori %t1, %t2 : i1
    %r = scf.if %t3 -> (i64) {
      scf.yield %cm10 : i64
    } else {
      // Dictionary content offset and initial repeat offsets.
      %dhas = arith.cmpi sgt, %dlen, %c0 : i64
      %co = scf.if %dhas -> (i64) {
        %p = llvm.call @zstd_dict_parse(%dict, %dlen, %reps) : (!llvm.ptr, i64, !llvm.ptr) -> i64
        scf.yield %p : i64
      } else {
        func.call @st64(%reps, %c0, %c1) : (!llvm.ptr, i64, i64) -> ()
        func.call @st64(%reps, %c1, %c4) : (!llvm.ptr, i64, i64) -> ()
        func.call @st64(%reps, %c2, %c8) : (!llvm.ptr, i64, i64) -> ()
        scf.yield %c0 : i64
      }
      %dbad = arith.cmpi slt, %co, %c0 : i64
      %r2 = scf.if %dbad -> (i64) {
        scf.yield %co : i64
      } else {
        %dcl = arith.subi %dlen, %co : i64
        %did = scf.if %dhas -> (i64) {
          %v = llvm.call @zdict_id(%dict, %dlen) : (!llvm.ptr, i64) -> i64
          scf.yield %v : i64
        } else {
          scf.yield %c0 : i64
        }
        %total = arith.addi %dcl, %n : i64
        %big = arith.cmpi sgt, %total, %MAX_INPUT : i64
        %csize = layout.size @zstd_cctx
        %r3 = scf.if %big -> (i64) {
          scf.yield %cm7 : i64
        } else {
          // Parameters and the workspace size from a context on the stack
          // (alloc_all's measuring pass), then one workspace holds the
          // context, the joined dictionary + input buffer and every table.
          %c63 = arith.constant 63 : i64
          %cm64 = arith.constant -64 : i64
          %z8 = arith.constant 0 : i8
          %tmp = llvm.alloca %csize x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
          %u0 = llvm.call @memset(%tmp, %z8, %csize) : (!llvm.ptr, i8, i64) -> !llvm.ptr
          func.call @set_params(%tmp, %level, %total) : (!llvm.ptr, i64, i64) -> ()
          layout.store %total, %tmp, @zstd_cctx::@len : i64, !llvm.ptr
          %hasd = arith.cmpi sgt, %dcl, %c0 : i64
          %hasn = arith.cmpi sgt, %n, %c0 : i64
          %join = arith.andi %hasd, %hasn : i1
          %need = scf.if %hasn -> (i64) {
            %a = func.call @alloc_all(%tmp, %n) : (!llvm.ptr, i64) -> i64
            scf.yield %a : i64
          } else {
            scf.yield %c0 : i64
          }
          %cs0 = arith.addi %csize, %c63 : i64
          %cs = arith.andi %cs0, %cm64 : i64
          %jb0 = arith.addi %total, %c63 : i64
          %jb1 = arith.andi %jb0, %cm64 : i64
          %jb = arith.select %join, %jb1, %c0 : i64
          %w0 = arith.addi %cs, %jb : i64
          %wsz = arith.addi %w0, %need : i64
          %kind = layout.constant @CWS_ZENC
          %cc = llvm.call @codec_ws_get(%kind, %wsz) : (i64, i64) -> !llvm.ptr
          %ccnull = llvm.icmp "eq" %cc, %null : !llvm.ptr
          %r4 = scf.if %ccnull -> (i64) {
            scf.yield %cm7 : i64
          } else {
            %u1 = llvm.call @memcpy(%cc, %tmp, %csize) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
            %jbuf = llvm.getelementptr %cc[%cs] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %buf = llvm.select %join, %jbuf, %src : i1, !llvm.ptr
            %tabs = llvm.getelementptr %jbuf[%jb] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            layout.store %tabs, %cc, @zstd_cctx::@ws_base : !llvm.ptr, !llvm.ptr
            layout.store %c0, %cc, @zstd_cctx::@ws_pos : i64, !llvm.ptr
            scf.if %join {
              %dc = llvm.getelementptr %dict[%co] : (!llvm.ptr, i64) -> !llvm.ptr, i8
              %u2 = llvm.call @memcpy(%buf, %dc, %dcl) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
              %bs = llvm.getelementptr %buf[%dcl] : (!llvm.ptr, i64) -> !llvm.ptr, i8
              %u3 = llvm.call @memcpy(%bs, %src, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
            }
            layout.store %buf, %cc, @zstd_cctx::@src : !llvm.ptr, !llvm.ptr
            %base = llvm.getelementptr %buf[%cm1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            layout.store %base, %cc, @zstd_cctx::@base : !llvm.ptr, !llvm.ptr
            layout.store %c1, %cc, @zstd_cctx::@next : i64, !llvm.ptr
            scf.if %hasn {
              %a = func.call @alloc_all(%cc, %n) : (!llvm.ptr, i64) -> i64
              %es = layout.load %cc, @zstd_cctx::@es : !llvm.ptr -> !llvm.ptr
              scf.for %k = %c0 to %c3 step %c1 : i64 {
                %rv = func.call @ld64(%reps, %k) : (!llvm.ptr, i64) -> i64
                layout.store %rv, %es, @zstd_es::@rep[%k] : i64, !llvm.ptr
              }
              scf.if %hasd {
                %dend = arith.addi %dcl, %c1 : i64
                llvm.call @zstd_mf_load(%cc, %dend) : (!llvm.ptr, i64) -> ()
              }
            }
            %f = func.call @encode_frame(%cc, %dst, %cap, %src, %n, %dcl, %did) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64) -> i64
            llvm.call @codec_ws_put(%kind, %cc) : (i64, !llvm.ptr) -> ()
            scf.yield %f : i64
          }
          scf.yield %r4 : i64
        }
        scf.yield %r3 : i64
      }
      scf.yield %r2 : i64
    }
    return %r : i64
  }

  // Job i of the parallel form into its slot of tmp (stride bytes), its
  // frame size or error into res[i].
  func.func private @enc_job(%tmp: !llvm.ptr, %stride: i64, %src: !llvm.ptr, %n: i64, %level: i64,
                             %dict: !llvm.ptr, %dlen: i64, %res: !llvm.ptr, %i: i64) {
    %job = layout.constant @ZSTD_JOB
    %lo = arith.muli %i, %job : i64
    %hi0 = arith.addi %lo, %job : i64
    %hi = arith.minui %hi0, %n : i64
    %len = arith.subi %hi, %lo : i64
    %o = arith.muli %i, %stride : i64
    %d = llvm.getelementptr %tmp[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %s = llvm.getelementptr %src[%lo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %r = func.call @encode(%d, %stride, %s, %len, %level, %dict, %dlen) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %rp = llvm.getelementptr %res[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %r, %rp : i64, !llvm.ptr
    return
  }

  // The parallel form (header): @ZSTD_JOB-byte jobs, one independent frame
  // each, encoded by work.parallel_for into slots of job + job / 256 + 256
  // bytes (above a frame of raw blocks: 3 bytes per 128 KiB block, the
  // header and the checksum) and concatenated in order; the first error in
  // job order wins.
  func.func private @encode_par(%dst: !llvm.ptr, %cap: i64, %src: !llvm.ptr, %n: i64, %level: i64,
                                %dict: !llvm.ptr, %dlen: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c256 = arith.constant 256 : i64
    %cm1 = arith.constant -1 : i64
    %cm7 = arith.constant -7 : i64
    %job = layout.constant @ZSTD_JOB
    %nj0 = arith.addi %n, %job : i64
    %nj1 = arith.subi %nj0, %c1 : i64
    %nj = arith.divui %nj1, %job : i64
    %slack = arith.divui %job, %c256 : i64
    %st0 = arith.addi %job, %slack : i64
    %stride = arith.addi %st0, %c256 : i64
    %tb = arith.muli %nj, %stride : i64
    %rb = arith.muli %nj, %c8 : i64
    %tmp = llvm.call @alloc(%tb) : (i64) -> !llvm.ptr
    %res = llvm.call @alloc(%rb) : (i64) -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %n0 = llvm.icmp "eq" %tmp, %null : !llvm.ptr
    %n1 = llvm.icmp "eq" %res, %null : !llvm.ptr
    %oom = arith.ori %n0, %n1 : i1
    %r = scf.if %oom -> (i64) {
      scf.yield %cm7 : i64
    } else {
      %par = llvm.call @sched_may_block() : () -> i1
      scf.if %par {
        work.parallel_for %c0 to %nj grain %c1 {
        ^bb0(%i: i64):
          func.call @enc_job(%tmp, %stride, %src, %n, %level, %dict, %dlen, %res, %i) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
          work.parallel_yield
        }
      } else {
        scf.for %i = %c0 to %nj step %c1 : i64 {
          func.call @enc_job(%tmp, %stride, %src, %n, %level, %dict, %dlen, %res, %i) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
        }
      }
      %tot = scf.for %i = %c0 to %nj step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
        %rp = llvm.getelementptr %res[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %ri = llvm.load %rp : !llvm.ptr -> i64
        %err = arith.cmpi slt, %acc, %c0 : i64
        %bad = arith.cmpi slt, %ri, %c0 : i64
        %sum = arith.addi %acc, %ri : i64
        %over = arith.cmpi ugt, %sum, %cap : i64
        %v0 = arith.select %over, %cm1, %sum : i64
        %v1 = arith.select %bad, %ri, %v0 : i64
        %v = arith.select %err, %acc, %v1 : i64
        scf.yield %v : i64
      }
      %ok = arith.cmpi sge, %tot, %c0 : i64
      scf.if %ok {
        %e = scf.for %i = %c0 to %nj step %c1 iter_args(%at = %c0) -> (i64) : i64 {
          %rp = llvm.getelementptr %res[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %ri = llvm.load %rp : !llvm.ptr -> i64
          %o = arith.muli %i, %stride : i64
          %s = llvm.getelementptr %tmp[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %d = llvm.getelementptr %dst[%at] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %u = llvm.call @memcpy(%d, %s, %ri) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
          %at1 = arith.addi %at, %ri : i64
          scf.yield %at1 : i64
        }
      }
      scf.yield %tot : i64
    }
    llvm.call @free(%tmp) : (!llvm.ptr) -> ()
    llvm.call @free(%res) : (!llvm.ptr) -> ()
    return %r : i64
  }

  // encode, or the job frames of encode_par from @ZSTD_PAR_MIN bytes on
  // (header).
  func.func private @encode_any(%dst: !llvm.ptr, %cap: i64, %src: !llvm.ptr, %n: i64, %level: i64,
                                %dict: !llvm.ptr, %dlen: i64) -> i64 {
    %min = layout.constant @ZSTD_PAR_MIN
    %big = arith.cmpi uge, %n, %min : i64
    %r = scf.if %big -> (i64) {
      %x = func.call @encode_par(%dst, %cap, %src, %n, %level, %dict, %dlen) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      scf.yield %x : i64
    } else {
      %x = func.call @encode(%dst, %cap, %src, %n, %level, %dict, %dlen) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      scf.yield %x : i64
    }
    return %r : i64
  }

  func.func @zstd_encode(%dst: !llvm.ptr, %cap: i64, %src: !llvm.ptr, %n: i64, %level: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %r = func.call @encode_any(%dst, %cap, %src, %n, %level, %null, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  func.func @zstd_compress_dict(%dst: !llvm.ptr, %cap: i64, %src: !llvm.ptr, %n: i64, %level: i64, %dict: !llvm.ptr, %dlen: i64) -> i64 {
    %r = func.call @encode_any(%dst, %cap, %src, %n, %level, %dict, %dlen) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    return %r : i64
  }
}
