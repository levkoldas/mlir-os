// MPEG-1 video variable-length codes and bit reader (ISO/IEC 11172-2:1993
// Annex B; used by media/codec/mpeg1v.mlir and mpeg1mb.mlir).
//
// The code tables below are Annex B's, written as (code, length[, value])
// columns; without a value column the value is the row index:
//   B.1   macroblock_address_increment - 1 (rows 0..32), then 33 =
//         macroblock_escape (adds 33) and 34 = macroblock_stuffing
//   B.2a-d macroblock_type per picture_coding_type (I, P, B, D) as flags
//         1 intra, 2 pattern, 4 motion_backward, 8 motion_forward, 16 quant
//   B.3   coded_block_pattern 0..63 (0 is never sent in MPEG-1; kept so
//         the table is the whole Annex B.3 / MPEG-2 B.9 set)
//   B.4   motion_code magnitude 0..16 (a sign bit follows nonzero codes)
//   B.5a/b dct_dc_size_luminance / _chrominance 0..8
//   B.5c  dct_coeff_next as run | level << 5 (sign bit follows), value 0
//         = escape; end_of_block ("10") and dct_coeff_first's "1s" are
//         matched by the macroblock decoder before this table.
//
// m1v_vlc_build expands them into direct lookup tables (layout
// @m1v_vlc): a table indexed by the next L bits (L = the longest code)
// holds len | value << 8 in every slot whose index starts with a code,
// so one load decodes a symbol (Annex B codes are prefix-free).  The DCT
// table's longest codes are 16 bits; instead of 2^16 slots it is split as
// libmpeg2 does: every code longer than 8 bits starts with six zeros, so
// the next 16 bits v decode through dct1[v >> 8] when v >= 1024 and
// through dct2[v & 1023] (bits 6..15) otherwise; 1280 slots in all.
// Build time O(sum of slots) = O(5504), once per decoder; decode O(1) per
// symbol.
//
// Bit reader over a @m1v_sctx (buf, len, bit): m1v_peek(s, n) returns the
// next n (1..57) bits MSB first from one unaligned big-endian 64-bit load
// (bytes past len read as zero, so a truncated slice ends in an invalid
// code instead of a read past the buffer), m1v_skip and m1v_get advance.
// m1v_vlc(s, table, L) decodes one symbol of a direct table and sets the
// context's sticky `err` (returning 0) when no code matches; m1v_dct
// returns the B.5c entry for the next bits without consuming them.
module {
  llvm.mlir.global internal constant @m1_mba_code(dense<[1, 3, 2, 3, 2, 3, 2, 7, 6, 11, 10, 9, 8, 7, 6, 23, 22, 21, 20, 19, 18, 35, 34, 33, 32, 31, 30, 29, 28, 27, 26, 25, 24, 8, 15]> : tensor<35xi16>) : !llvm.array<35 x i16>
  llvm.mlir.global internal constant @m1_mba_len(dense<[1, 3, 3, 4, 4, 5, 5, 7, 7, 8, 8, 8, 8, 8, 8, 10, 10, 10, 10, 10, 10, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11]> : tensor<35xi8>) : !llvm.array<35 x i8>
  llvm.mlir.global internal constant @m1_mbt_i_code(dense<[1, 1]> : tensor<2xi16>) : !llvm.array<2 x i16>
  llvm.mlir.global internal constant @m1_mbt_i_len(dense<[1, 2]> : tensor<2xi8>) : !llvm.array<2 x i8>
  llvm.mlir.global internal constant @m1_mbt_i_val(dense<[1, 17]> : tensor<2xi16>) : !llvm.array<2 x i16>
  llvm.mlir.global internal constant @m1_mbt_p_code(dense<[1, 1, 1, 3, 2, 1, 1]> : tensor<7xi16>) : !llvm.array<7 x i16>
  llvm.mlir.global internal constant @m1_mbt_p_len(dense<[1, 2, 3, 5, 5, 5, 6]> : tensor<7xi8>) : !llvm.array<7 x i8>
  llvm.mlir.global internal constant @m1_mbt_p_val(dense<[10, 2, 8, 1, 26, 18, 17]> : tensor<7xi16>) : !llvm.array<7 x i16>
  llvm.mlir.global internal constant @m1_mbt_b_code(dense<[2, 3, 2, 3, 2, 3, 3, 2, 3, 2, 1]> : tensor<11xi16>) : !llvm.array<11 x i16>
  llvm.mlir.global internal constant @m1_mbt_b_len(dense<[2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 6]> : tensor<11xi8>) : !llvm.array<11 x i8>
  llvm.mlir.global internal constant @m1_mbt_b_val(dense<[12, 14, 4, 6, 8, 10, 1, 30, 26, 22, 17]> : tensor<11xi16>) : !llvm.array<11 x i16>
  llvm.mlir.global internal constant @m1_mbt_d_code(dense<[1]> : tensor<1xi16>) : !llvm.array<1 x i16>
  llvm.mlir.global internal constant @m1_mbt_d_len(dense<[1]> : tensor<1xi8>) : !llvm.array<1 x i8>
  llvm.mlir.global internal constant @m1_mbt_d_val(dense<[1]> : tensor<1xi16>) : !llvm.array<1 x i16>
  llvm.mlir.global internal constant @m1_cbp_code(dense<[1, 11, 9, 13, 13, 23, 19, 31, 12, 22, 18, 30, 19, 27, 23, 19, 11, 21, 17, 29, 17, 25, 21, 17, 15, 15, 13, 3, 15, 11, 7, 7, 10, 20, 16, 28, 14, 14, 12, 2, 16, 24, 20, 16, 14, 10, 6, 6, 18, 26, 22, 18, 13, 9, 5, 5, 12, 8, 4, 4, 7, 10, 8, 12]> : tensor<64xi16>) : !llvm.array<64 x i16>
  llvm.mlir.global internal constant @m1_cbp_len(dense<[9, 5, 5, 6, 4, 7, 7, 8, 4, 7, 7, 8, 5, 8, 8, 8, 4, 7, 7, 8, 5, 8, 8, 8, 6, 8, 8, 9, 5, 8, 8, 9, 4, 7, 7, 8, 6, 8, 8, 9, 5, 8, 8, 8, 5, 8, 8, 9, 5, 8, 8, 8, 5, 8, 8, 9, 5, 8, 8, 9, 3, 5, 5, 6]> : tensor<64xi8>) : !llvm.array<64 x i8>
  llvm.mlir.global internal constant @m1_mv_code(dense<[1, 1, 1, 1, 3, 5, 4, 3, 11, 10, 9, 17, 16, 15, 14, 13, 12]> : tensor<17xi16>) : !llvm.array<17 x i16>
  llvm.mlir.global internal constant @m1_mv_len(dense<[1, 2, 3, 4, 6, 7, 7, 7, 9, 9, 9, 10, 10, 10, 10, 10, 10]> : tensor<17xi8>) : !llvm.array<17 x i8>
  llvm.mlir.global internal constant @m1_dcl_code(dense<[4, 0, 1, 5, 6, 14, 30, 62, 126]> : tensor<9xi16>) : !llvm.array<9 x i16>
  llvm.mlir.global internal constant @m1_dcl_len(dense<[3, 2, 2, 3, 3, 4, 5, 6, 7]> : tensor<9xi8>) : !llvm.array<9 x i8>
  llvm.mlir.global internal constant @m1_dcc_code(dense<[0, 1, 2, 6, 14, 30, 62, 126, 254]> : tensor<9xi16>) : !llvm.array<9 x i16>
  llvm.mlir.global internal constant @m1_dcc_len(dense<[2, 2, 2, 3, 4, 5, 6, 7, 8]> : tensor<9xi8>) : !llvm.array<9 x i8>
  llvm.mlir.global internal constant @m1_dct_code(dense<[3, 4, 5, 6, 38, 33, 10, 29, 24, 19, 16, 26, 25, 24, 23, 31, 30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17, 16, 24, 23, 22, 21, 20, 19, 18, 17, 16, 3, 6, 37, 12, 27, 22, 21, 31, 30, 29, 28, 27, 26, 25, 19, 18, 17, 16, 5, 4, 11, 20, 20, 7, 36, 28, 19, 6, 15, 18, 7, 9, 18, 5, 30, 20, 4, 21, 7, 17, 5, 17, 39, 16, 35, 26, 34, 25, 32, 24, 14, 23, 13, 22, 8, 21, 31, 26, 25, 23, 22, 31, 30, 29, 28, 27, 31, 30, 29, 28, 27, 1]> : tensor<112xi16>) : !llvm.array<112 x i16>
  llvm.mlir.global internal constant @m1_dct_len(dense<[2, 4, 5, 7, 8, 8, 10, 12, 12, 12, 12, 13, 13, 13, 13, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 15, 15, 15, 15, 15, 15, 15, 15, 15, 3, 6, 8, 10, 12, 13, 13, 15, 15, 15, 15, 15, 15, 15, 16, 16, 16, 16, 4, 7, 10, 12, 13, 5, 8, 12, 13, 5, 10, 12, 6, 10, 13, 6, 12, 16, 6, 12, 7, 12, 7, 13, 8, 13, 8, 16, 8, 16, 8, 16, 10, 16, 10, 16, 10, 16, 12, 12, 12, 12, 12, 13, 13, 13, 13, 13, 16, 16, 16, 16, 16, 6]> : tensor<112xi8>) : !llvm.array<112 x i8>
  llvm.mlir.global internal constant @m1_dct_val(dense<[32, 64, 96, 128, 160, 192, 224, 256, 288, 320, 352, 384, 416, 448, 480, 512, 544, 576, 608, 640, 672, 704, 736, 768, 800, 832, 864, 896, 928, 960, 992, 1024, 1056, 1088, 1120, 1152, 1184, 1216, 1248, 1280, 33, 65, 97, 129, 161, 193, 225, 257, 289, 321, 353, 385, 417, 449, 481, 513, 545, 577, 34, 66, 98, 130, 162, 35, 67, 99, 131, 36, 68, 100, 37, 69, 101, 38, 70, 102, 39, 71, 40, 72, 41, 73, 42, 74, 43, 75, 44, 76, 45, 77, 46, 78, 47, 79, 48, 80, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 0]> : tensor<112xi16>) : !llvm.array<112 x i16>
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr

  // Writes len | value << 8 into every slot of the 2^L-entry table whose
  // index starts with one of the n codes of length lo..hi; `drop` leading
  // code bits (known zeros) are not part of the index.  Values are
  // vals[i], or i when vals is null.
  func.func private @fill(%tab: !llvm.ptr, %L: i64, %codes: !llvm.ptr, %lens: !llvm.ptr, %vals: !llvm.ptr,
                          %n: i64, %drop: i64, %lo: i64, %hi: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %hasv = llvm.icmp "ne" %vals, %z : !llvm.ptr
    scf.for %i = %c0 to %n step %c1 : i64 {
      %lp = llvm.getelementptr %lens[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %l8 = llvm.load %lp : !llvm.ptr -> i8
      %len = arith.extui %l8 : i8 to i64
      %ge = arith.cmpi uge, %len, %lo : i64
      %le = arith.cmpi ule, %len, %hi : i64
      %use = arith.andi %ge, %le : i1
      scf.if %use {
        %cp = llvm.getelementptr %codes[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i16
        %c16 = llvm.load %cp : !llvm.ptr -> i16
        %code = arith.extui %c16 : i16 to i64
        %v = scf.if %hasv -> (i64) {
          %vp = llvm.getelementptr %vals[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i16
          %v16 = llvm.load %vp : !llvm.ptr -> i16
          %v64 = arith.extui %v16 : i16 to i64
          scf.yield %v64 : i64
        } else {
          scf.yield %i : i64
        }
        %ilen = arith.subi %len, %drop : i64
        %sh = arith.subi %L, %ilen : i64
        %base = arith.shli %code, %sh : i64
        %cnt = arith.shli %c1, %sh : i64
        %vs = arith.shli %v, %c8 : i64
        %e64 = arith.ori %len, %vs : i64
        %e = arith.trunci %e64 : i64 to i32
        scf.for %j = %c0 to %cnt step %c1 : i64 {
          %k = arith.addi %base, %j : i64
          %tp = llvm.getelementptr %tab[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i32
          llvm.store %e, %tp : i32, !llvm.ptr
        }
      }
    }
    return
  }

  // Fills a whole-code table: every code of the list, index = next L bits.
  func.func private @fill_all(%tab: !llvm.ptr, %L: i64, %codes: !llvm.ptr, %lens: !llvm.ptr, %vals: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    func.call @fill(%tab, %L, %codes, %lens, %vals, %n, %c0, %c1, %c16)
      : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> ()
    return
  }

  // Builds the lookup tables of layout @m1v_vlc at t.
  func.func @m1v_vlc_build(%t: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %c16 = arith.constant 16 : i64
    %c17 = arith.constant 17 : i64
    %c35 = arith.constant 35 : i64
    %c64 = arith.constant 64 : i64
    %c112 = arith.constant 112 : i64
    %c128 = arith.constant 128 : i64
    %c192 = arith.constant 192 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %zb = arith.constant 0 : i8
    %sz = layout.size @m1v_vlc
    %u = llvm.call @memset(%t, %zb, %sz) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %mba = layout.addr %t, @m1v_vlc::@mba : !llvm.ptr
    %mba_c = llvm.mlir.addressof @m1_mba_code : !llvm.ptr
    %mba_l = llvm.mlir.addressof @m1_mba_len : !llvm.ptr
    func.call @fill_all(%mba, %c11, %mba_c, %mba_l, %z, %c35) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    %ti = layout.addr %t, @m1v_vlc::@mbt[%c0] : !llvm.ptr
    %ti_c = llvm.mlir.addressof @m1_mbt_i_code : !llvm.ptr
    %ti_l = llvm.mlir.addressof @m1_mbt_i_len : !llvm.ptr
    %ti_v = llvm.mlir.addressof @m1_mbt_i_val : !llvm.ptr
    func.call @fill_all(%ti, %c6, %ti_c, %ti_l, %ti_v, %c2) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    %tp = layout.addr %t, @m1v_vlc::@mbt[%c64] : !llvm.ptr
    %tp_c = llvm.mlir.addressof @m1_mbt_p_code : !llvm.ptr
    %tp_l = llvm.mlir.addressof @m1_mbt_p_len : !llvm.ptr
    %tp_v = llvm.mlir.addressof @m1_mbt_p_val : !llvm.ptr
    func.call @fill_all(%tp, %c6, %tp_c, %tp_l, %tp_v, %c7) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    %tb = layout.addr %t, @m1v_vlc::@mbt[%c128] : !llvm.ptr
    %tb_c = llvm.mlir.addressof @m1_mbt_b_code : !llvm.ptr
    %tb_l = llvm.mlir.addressof @m1_mbt_b_len : !llvm.ptr
    %tb_v = llvm.mlir.addressof @m1_mbt_b_val : !llvm.ptr
    func.call @fill_all(%tb, %c6, %tb_c, %tb_l, %tb_v, %c11) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    %td = layout.addr %t, @m1v_vlc::@mbt[%c192] : !llvm.ptr
    %td_c = llvm.mlir.addressof @m1_mbt_d_code : !llvm.ptr
    %td_l = llvm.mlir.addressof @m1_mbt_d_len : !llvm.ptr
    %td_v = llvm.mlir.addressof @m1_mbt_d_val : !llvm.ptr
    func.call @fill_all(%td, %c6, %td_c, %td_l, %td_v, %c1) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    %cbp = layout.addr %t, @m1v_vlc::@cbp : !llvm.ptr
    %cbp_c = llvm.mlir.addressof @m1_cbp_code : !llvm.ptr
    %cbp_l = llvm.mlir.addressof @m1_cbp_len : !llvm.ptr
    func.call @fill_all(%cbp, %c9, %cbp_c, %cbp_l, %z, %c64) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    %mv = layout.addr %t, @m1v_vlc::@mv : !llvm.ptr
    %mv_c = llvm.mlir.addressof @m1_mv_code : !llvm.ptr
    %mv_l = llvm.mlir.addressof @m1_mv_len : !llvm.ptr
    func.call @fill_all(%mv, %c10, %mv_c, %mv_l, %z, %c17) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    %dcl = layout.addr %t, @m1v_vlc::@dcl : !llvm.ptr
    %dcl_c = llvm.mlir.addressof @m1_dcl_code : !llvm.ptr
    %dcl_l = llvm.mlir.addressof @m1_dcl_len : !llvm.ptr
    func.call @fill_all(%dcl, %c7, %dcl_c, %dcl_l, %z, %c9) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    %dcc = layout.addr %t, @m1v_vlc::@dcc : !llvm.ptr
    %dcc_c = llvm.mlir.addressof @m1_dcc_code : !llvm.ptr
    %dcc_l = llvm.mlir.addressof @m1_dcc_len : !llvm.ptr
    func.call @fill_all(%dcc, %c8, %dcc_c, %dcc_l, %z, %c9) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    %d1 = layout.addr %t, @m1v_vlc::@dct1 : !llvm.ptr
    %d2 = layout.addr %t, @m1v_vlc::@dct2 : !llvm.ptr
    %dct_c = llvm.mlir.addressof @m1_dct_code : !llvm.ptr
    %dct_l = llvm.mlir.addressof @m1_dct_len : !llvm.ptr
    %dct_v = llvm.mlir.addressof @m1_dct_val : !llvm.ptr
    func.call @fill(%d1, %c8, %dct_c, %dct_l, %dct_v, %c112, %c0, %c1, %c8)
      : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> ()
    func.call @fill(%d2, %c10, %dct_c, %dct_l, %dct_v, %c112, %c6, %c9, %c16)
      : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> ()
    return
  }

  //===-- bit reader ------------------------------------------------------===//

  func.func @m1v_peek(%s: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c64 = arith.constant 64 : i64
    %buf = layout.load %s, @m1v_sctx::@buf : !llvm.ptr -> !llvm.ptr
    %len = layout.load %s, @m1v_sctx::@len : !llvm.ptr -> i64
    %bit = layout.load %s, @m1v_sctx::@bit : !llvm.ptr -> i64
    %byte = arith.shrui %bit, %c3 : i64
    %e8 = arith.addi %byte, %c8 : i64
    %fast = arith.cmpi ule, %e8, %len : i64
    %w = scf.if %fast -> (i64) {
      %p = llvm.getelementptr %buf[%byte] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %raw = llvm.load %p {alignment = 1 : i64} : !llvm.ptr -> i64
      %be = llvm.intr.bswap(%raw) : (i64) -> i64
      scf.yield %be : i64
    } else {
      %acc = scf.for %k = %c0 to %c8 step %c1 iter_args(%a = %c0) -> (i64) : i64 {
        %at = arith.addi %byte, %k : i64
        %in = arith.cmpi ult, %at, %len : i64
        %b = scf.if %in -> (i64) {
          %p = llvm.getelementptr %buf[%at] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %v = llvm.load %p : !llvm.ptr -> i8
          %v64 = arith.extui %v : i8 to i64
          scf.yield %v64 : i64
        } else {
          scf.yield %c0 : i64
        }
        %sh = arith.shli %a, %c8 : i64
        %na = arith.ori %sh, %b : i64
        scf.yield %na : i64
      }
      scf.yield %acc : i64
    }
    %off = arith.andi %bit, %c7 : i64
    %al = arith.shli %w, %off : i64
    %rs = arith.subi %c64, %n : i64
    %v = arith.shrui %al, %rs : i64
    return %v : i64
  }

  func.func @m1v_skip(%s: !llvm.ptr, %n: i64) {
    %bit = layout.load %s, @m1v_sctx::@bit : !llvm.ptr -> i64
    %nb = arith.addi %bit, %n : i64
    layout.store %nb, %s, @m1v_sctx::@bit : i64, !llvm.ptr
    return
  }

  // The next n (0..57) bits, consumed.
  func.func @m1v_get(%s: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %zero = arith.cmpi eq, %n, %c0 : i64
    %r = scf.if %zero -> (i64) {
      scf.yield %c0 : i64
    } else {
      %v = func.call @m1v_peek(%s, %n) : (!llvm.ptr, i64) -> i64
      func.call @m1v_skip(%s, %n) : (!llvm.ptr, i64) -> ()
      scf.yield %v : i64
    }
    return %r : i64
  }

  // One symbol of a direct table of 2^L entries; 0 and `err` set when the
  // next bits start no code.
  func.func @m1v_vlc(%s: !llvm.ptr, %tab: !llvm.ptr, %L: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c255 = arith.constant 255 : i64
    %ix = func.call @m1v_peek(%s, %L) : (!llvm.ptr, i64) -> i64
    %p = llvm.getelementptr %tab[%ix] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %e32 = llvm.load %p : !llvm.ptr -> i32
    %e = arith.extui %e32 : i32 to i64
    %len = arith.andi %e, %c255 : i64
    %bad = arith.cmpi eq, %len, %c0 : i64
    scf.if %bad {
      layout.store %c1, %s, @m1v_sctx::@err : i64, !llvm.ptr
    } else {
      func.call @m1v_skip(%s, %len) : (!llvm.ptr, i64) -> ()
    }
    %v = arith.shrui %e, %c8 : i64
    return %v : i64
  }

  // The B.5c entry (len | value << 8, 0 for no code) for the next bits,
  // not consumed.
  func.func @m1v_dct(%s: !llvm.ptr, %t: !llvm.ptr) -> i64 {
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c1023 = arith.constant 1023 : i64
    %c1024 = arith.constant 1024 : i64
    %v = func.call @m1v_peek(%s, %c16) : (!llvm.ptr, i64) -> i64
    %short = arith.cmpi uge, %v, %c1024 : i64
    %p = scf.if %short -> (!llvm.ptr) {
      %i = arith.shrui %v, %c8 : i64
      %q = layout.addr %t, @m1v_vlc::@dct1[%i] : !llvm.ptr
      scf.yield %q : !llvm.ptr
    } else {
      %i = arith.andi %v, %c1023 : i64
      %q = layout.addr %t, @m1v_vlc::@dct2[%i] : !llvm.ptr
      scf.yield %q : !llvm.ptr
    }
    %e32 = llvm.load %p : !llvm.ptr -> i32
    %e = arith.extui %e32 : i32 to i64
    return %e : i64
  }
}
