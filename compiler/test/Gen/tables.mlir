// RUN: r0-gen tables %S/../../../guest/render/fonts/Geist-Regular.ttf %S/../../../guest/render/fonts/NotoSansCJKsc-subset.ttf -o %t && FileCheck %s < %t && r0-opt %t > /dev/null
// CRC-32C table entry 1 is 0xF26B8303, CRC-32/IEEE entry 1 is 0x77073096
// (standard tables).  The tables are slicing-by-8 (8 x 256 entries); table 1
// entry 1 is 0x13A29877 for CRC-32C and 0x191B3141 for CRC-32/IEEE.
// CHECK: @CRC32C_T(dense<[0, -227835133,
// CHECK-SAME: , 0, 329422967,
// CHECK-SAME: tensor<2048xi32>
// CHECK: @CRC32_IEEE_T(dense<[0, 1996959894,
// CHECK-SAME: , 0, 421212481,
// CHECK-SAME: tensor<2048xi32>
// CRC combination operands x^(2^k) mod P (zlib x2n_table): x^1, x^2,
// x^4, x^8, x^16 are single bits (bit 31 = x^0), x^32 mod P is the
// reflected polynomial itself.
// CHECK: @CRC32C_X2N(dense<[1073741824, 536870912, 134217728, 8388608, 32768, -2097792136,
// CHECK-SAME: tensor<32xi32>
// CHECK: @CRC32_IEEE_X2N(dense<[1073741824, 536870912, 134217728, 8388608, 32768, -306674912,
// CHECK-SAME: tensor<32xi32>
// MSB-first slicing-by-8 tables (right-aligned entries): CRC-16/CCITT
// entry 1 is the polynomial 0x1021, table 1 entry 1 is x^24 mod P =
// 0x3331; FLAC's CRC-16 entry 1 is 0x8005; CRC-64/ECMA-182 entry 1 is its
// polynomial.  The combination operands x^(2^k) mod P start x^1, x^2,
// x^4, x^8 and reach x^16 mod P = the polynomial for the 16-bit CRC and
// x^64 mod P for the 64-bit one (64 entries each).
// CHECK: @CRC16_CCITT_T(dense<[0, 4129, 8258,
// CHECK-SAME: , 0, 13105,
// CHECK-SAME: tensor<2048xi16>
// CHECK: @CRC16_CCITT_X2N(dense<[2, 4, 16, 256, 4129,
// CHECK-SAME: tensor<64xi64>
// CHECK: @FLAC_CRC16_T(dense<[0, -32763,
// CHECK-SAME: tensor<2048xi16>
// CHECK: @CRC64_ECMA_T(dense<[0, 4823603603198064275,
// CHECK-SAME: tensor<2048xi64>
// CHECK: @CRC64_ECMA_X2N(dense<[2, 4, 16, 256, 65536, 4294967296, 4823603603198064275,
// CHECK-SAME: tensor<64xi64>
// CHECK-NOT: MPEG
// CHECK: @ADPCM_STEP_T(dense<[7, 8, 9,
// CHECK-SAME: 32767]>
// CHECK: @ADPCM_INDEX_T(dense<[-1, -1, -1, -1, 2, 4, 6, 8,
// zstd (RFC 8878): code baselines, and the predefined decoding tables of
// Appendix A, entry baseline | extra bits << 32 | state bits << 40 |
// next-state base << 48.  Literals_Length state 0 is symbol 0 with 4 bits
// and base 0, state 1 symbol 0 with 4 bits and base 16, state 2 symbol 1
// with 5 bits and base 32; Offset state 0 is code 0 (baseline 1, 0 extra
// bits) with 5 bits; Match_Length state 0 is symbol 0 (baseline 3) with 6
// bits.
// CHECK: @ZSTD_LL_BASE(dense<[0, 1, 2,
// CHECK-SAME: 65536]> : tensor<36xi32>
// CHECK: @ZSTD_LL_BITS(
// CHECK: @ZSTD_ML_BASE(dense<[3, 4, 5,
// CHECK-SAME: 65539]> : tensor<53xi32>
// CHECK: @ZSTD_ML_BITS(
// CHECK: @ZSTD_PREDEF_LL(dense<[4398046511104, 4507997673881600, 9012696812879873,
// CHECK-SAME: tensor<64xi64>
// CHECK: @ZSTD_PREDEF_OF(dense<[5497558138881,
// CHECK-SAME: tensor<32xi64>
// CHECK: @ZSTD_PREDEF_ML(dense<[6597069766659,
// CHECK-SAME: tensor<64xi64>
// IPv4 templates and their one's-complement sums: 0x4500, and 0x46c0 +
// 0x0100 (TTL 1) + 0x9404 (Router Alert) for the 24-byte header.
// CHECK: @IP4_HDR_T(dense<[69, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]>
// CHECK: @IP4_HDR_SUM(17664 : i64)
// CHECK: @IP4_RA_HDR_T(dense<[70, -64, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -108, 4, 0, 0]>
// CHECK: @IP4_RA_HDR_SUM(56260 : i64)
// SYN options for sack | ts << 1 | ws << 2: MSS alone, + NOP NOP
// SACK-permitted, + NOP NOP timestamps, SACK-permitted + timestamps, and
// each with NOP window scale.
// CHECK: @TCP_SYN_OPT_T(dense<[2, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 4, 0, 0, 1, 1, 4, 2,
// CHECK: @TCP_SYN_OPT_LEN(dense<[4, 8, 16, 16, 8, 12, 20, 20]>
// The fonts are embedded byte for byte in command-line order: sfnt version
// 0x00010000, then the table count of each committed subset (14 and 12).
// CHECK: @FONT_TTF_0(dense<[0, 1, 0, 0, 0, 14,
// CHECK-SAME: tensor<78216xi8>
// CHECK: @FONT_TTF_0_LEN(78216 : i64)
// CHECK: @FONT_TTF_1(dense<[0, 1, 0, 0, 0, 12,
// CHECK-SAME: tensor<509912xi8>
// CHECK: @FONT_TTF_1_LEN(509912 : i64)
// One glyph-index table for both fonts (key font << 21 | code point).
// CHECK: @FONT_CMAP_S1(
// CHECK: @FONT_CMAP_S2(
// CHECK: @FONT_CMAP_S3(
// CHECK: @FONT_CMAP_HI(
// CHECK: @FONT_CMAP_LO(
