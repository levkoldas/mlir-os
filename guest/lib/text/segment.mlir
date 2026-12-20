// Unicode text segmentation (UAX #29 "Unicode Text Segmentation",
// revision 49 for Unicode 18.0.0): extended grapheme cluster boundaries
// (§3.1.1, rules GB1-GB999 including GB9c's Indic conjunct rule in its
// 18.0 form `\p{InCB=Linker} \p{InCB=Extend}* x \p{InCB=Consonant}`,
// GB11 emoji ZWJ sequences and GB12/GB13 regional indicator pairs) and
// default word boundaries (§4.1.1, rules WB1-WB999), over UTF-8 text.
// Positions are byte offsets at code point starts; code points come from
// utf8_next (ill-formed bytes are U+FFFD units) and properties from
// ucd_props (lib/text/ucd.mlir).
//
// Each rule pair is decided by a boundary predicate at one position that
// reads the code points on both sides and, only where a rule needs it,
// walks over the run of context it names: the InCB=Extend run before a
// consonant (GB9c), the Extend run before a ZWJ (GB11), the regional
// indicators before a pair (GB12/GB13, WB15/WB16), and for words the
// nearest non-ignored code points around the position (WB4: Extend,
// Format and ZWJ attach to what precedes them).  The same predicate
// serves both directions, so forward and backward iteration agree (the
// boundary-predicate formulation of UAX #29 §6.3, as in ICU's rule-based
// iterator's lookbehind handling).  The official GraphemeBreakTest and
// WordBreakTest pass in full (guest/test/lib/text/segment_test.mlir).
//
// API (buf, len: UTF-8 text; pos a code point start):
//   gc_next(buf, len, pos) -> next grapheme cluster boundary > pos (len at
//       the end, len for pos >= len)
//   gc_prev(buf, len, pos) -> previous boundary < pos (0 at the start)
//   wb_next(buf, len, pos), wb_prev(buf, len, pos)   word boundaries, same
//       conventions
//   wb_is_word(buf, len, start, end) -> i1   the segment [start, end) holds
//       a letter (Lu..Lo, so ideographs and kana), or a number (Nd..No):
//       the word segments an editor stops on, as opposed to spaces and
//       punctuation
//
// Complexity: each step is O(k) for a cluster or word of k code points,
// times the length of the context runs above (bounded by the run of
// Extend/RI/ignorable code points next to the position, constant for
// ordinary text); O(1) space.
module {
  func.func private @utf8_next(!llvm.ptr, i64, i64, !llvm.ptr) -> i64
  func.func private @utf8_prev(!llvm.ptr, i64, i64) -> i64
  func.func private @ucd_props(i64) -> i64

  // Property record of the code point that starts at byte i < len.
  func.func private @seg_rec(%buf: !llvm.ptr, %len: i64, %i: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %slot = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %nx1 = func.call @utf8_next(%buf, %len, %i, %slot) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %cp = llvm.load %slot : !llvm.ptr -> i64
    %rec2 = func.call @ucd_props(%cp) : (i64) -> i64
    return %rec2 : i64
  }

  // Field (shift, mask) of a record.
  func.func private @seg_field(%rec: i64, %shift: i64, %mask: i64) -> i64 {
    %v1 = arith.shrui %rec, %shift : i64
    %v2 = arith.andi %v1, %mask : i64
    return %v2 : i64
  }

  // Walks back from pos over the code points whose field (shift, mask) lies
  // in [lo, hi]: (start of the nearest code point before pos outside the
  // range, or -1 at the start of the text; its record (0 at the start); the
  // number of code points walked over).
  func.func private @seg_walk(%buf: !llvm.ptr, %len: i64, %pos: i64, %shift: i64, %mask: i64, %lo: i64, %hi: i64) -> (i64, i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %false = arith.constant false
    %w:4 = scf.while (%i = %pos, %n = %c0) : (i64, i64) -> (i64, i64, i64, i1) {
      %b1 = arith.cmpi sle, %i, %c0 : i64
      %i2:4 = scf.if %b1 -> (i64, i64, i64, i1) {
        scf.yield %cm1, %c0, %n, %false : i64, i64, i64, i1
      } else {
        %j3 = func.call @utf8_prev(%buf, %len, %i) : (!llvm.ptr, i64, i64) -> i64
        %rec4 = func.call @seg_rec(%buf, %len, %j3) : (!llvm.ptr, i64, i64) -> i64
        %f5 = func.call @seg_field(%rec4, %shift, %mask) : (i64, i64, i64) -> i64
        %b6 = arith.cmpi sge, %f5, %lo : i64
        %b7 = arith.cmpi sle, %f5, %hi : i64
        %b8 = arith.andi %b6, %b7 : i1
        scf.yield %j3, %rec4, %n, %b8 : i64, i64, i64, i1
      }
      scf.condition(%i2#3) %i2#0, %i2#1, %i2#2, %i2#3 : i64, i64, i64, i1
    } do {
    ^bb0(%j: i64, %r: i64, %k: i64, %in: i1):
      %k1 = arith.addi %k, %c1 : i64
      scf.yield %j, %k1 : i64, i64
    }
    return %w#0, %w#1, %w#2 : i64, i64, i64
  }

  // Walks forward from pos over the code points whose field (shift, mask)
  // lies in [lo, hi]: (start of the first code point at or after pos outside
  // the range, or -1 at the end of the text; its record, 0 at the end).
  func.func private @seg_walk_fwd(%buf: !llvm.ptr, %len: i64, %pos: i64, %shift: i64, %mask: i64, %lo: i64, %hi: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %cm1 = arith.constant -1 : i64
    %false = arith.constant false
    %c1 = arith.constant 1 : i64
    %slot = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %w:3 = scf.while (%i = %pos) : (i64) -> (i64, i64, i1) {
      %b1 = arith.cmpi sge, %i, %len : i64
      %i2:3 = scf.if %b1 -> (i64, i64, i1) {
        scf.yield %cm1, %c0, %false : i64, i64, i1
      } else {
        %rec3 = func.call @seg_rec(%buf, %len, %i) : (!llvm.ptr, i64, i64) -> i64
        %f4 = func.call @seg_field(%rec3, %shift, %mask) : (i64, i64, i64) -> i64
        %b5 = arith.cmpi sge, %f4, %lo : i64
        %b6 = arith.cmpi sle, %f4, %hi : i64
        %b7 = arith.andi %b5, %b6 : i1
        scf.yield %i, %rec3, %b7 : i64, i64, i1
      }
      scf.condition(%i2#2) %i2#0, %i2#1, %i2#2 : i64, i64, i1
    } do {
    ^bb0(%j: i64, %r: i64, %in: i1):
      %nx = func.call @utf8_next(%buf, %len, %j, %slot) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
      scf.yield %nx : i64
    }
    return %w#0, %w#1 : i64, i64
  }

  // UAX #29 extended grapheme cluster boundary at byte q, 0 < q < len, q
  // the start of a code point: rules GB3-GB13 (GB1, GB2 and GB999 are the
  // callers' ends and default).
  func.func private @gc_is_boundary(%buf: !llvm.ptr, %len: i64, %q: i64) -> i1 {
    %gcb_shift = layout.constant @UCD_GCB_SHIFT
    %gcb_mask = layout.constant @UCD_GCB_MASK
    %gcb_cr = layout.constant @UCD_GCB_CR
    %gcb_lf = layout.constant @UCD_GCB_LF
    %gcb_cn = layout.constant @UCD_GCB_CN
    %gcb_l = layout.constant @UCD_GCB_L
    %gcb_v = layout.constant @UCD_GCB_V
    %gcb_lv = layout.constant @UCD_GCB_LV
    %gcb_lvt = layout.constant @UCD_GCB_LVT
    %gcb_t = layout.constant @UCD_GCB_T
    %gcb_ex = layout.constant @UCD_GCB_EX
    %gcb_zwj = layout.constant @UCD_GCB_ZWJ
    %gcb_sm = layout.constant @UCD_GCB_SM
    %gcb_pp = layout.constant @UCD_GCB_PP
    %incb_shift = layout.constant @UCD_INCB_SHIFT
    %incb_mask = layout.constant @UCD_INCB_MASK
    %incb_consonant = layout.constant @UCD_INCB_Consonant
    %incb_extend = layout.constant @UCD_INCB_Extend
    %c0 = arith.constant 0 : i64
    %incb_linker = layout.constant @UCD_INCB_Linker
    %false = arith.constant false
    %extpict_shift = layout.constant @UCD_EXTPICT_SHIFT
    %extpict_mask = layout.constant @UCD_EXTPICT_MASK
    %gcb_ri = layout.constant @UCD_GCB_RI
    %c1 = arith.constant 1 : i64
    %true = arith.constant true
    %p1 = func.call @utf8_prev(%buf, %len, %q) : (!llvm.ptr, i64, i64) -> i64
    %ra2 = func.call @seg_rec(%buf, %len, %p1) : (!llvm.ptr, i64, i64) -> i64
    %rb3 = func.call @seg_rec(%buf, %len, %q) : (!llvm.ptr, i64, i64) -> i64
    %gcb4 = func.call @seg_field(%ra2, %gcb_shift, %gcb_mask) : (i64, i64, i64) -> i64
    %gcb5 = func.call @seg_field(%rb3, %gcb_shift, %gcb_mask) : (i64, i64, i64) -> i64
    // GB3: CR x LF.  GB4, GB5: break around controls (CN, CR, LF are
    // consecutive values).
    %b6 = arith.cmpi eq, %gcb4, %gcb_cr : i64
    %b7 = arith.cmpi eq, %gcb5, %gcb_lf : i64
    %b8 = arith.andi %b6, %b7 : i1
    %b9 = arith.cmpi sge, %gcb4, %gcb_cn : i64
    %b10 = arith.cmpi sle, %gcb4, %gcb_lf : i64
    %b11 = arith.andi %b9, %b10 : i1
    %b12 = arith.cmpi sge, %gcb5, %gcb_cn : i64
    %b13 = arith.cmpi sle, %gcb5, %gcb_lf : i64
    %b14 = arith.andi %b12, %b13 : i1
    %b15 = arith.ori %b11, %b14 : i1
    // GB6-GB8: Hangul syllable sequences.
    %b16 = arith.cmpi eq, %gcb4, %gcb_l : i64
    %b17 = arith.cmpi eq, %gcb5, %gcb_l : i64
    %b18 = arith.cmpi eq, %gcb5, %gcb_v : i64
    %b19 = arith.cmpi eq, %gcb5, %gcb_lv : i64
    %b20 = arith.cmpi eq, %gcb5, %gcb_lvt : i64
    %b21 = arith.ori %b17, %b18 : i1
    %b22 = arith.ori %b21, %b19 : i1
    %b23 = arith.ori %b22, %b20 : i1
    %b24 = arith.andi %b16, %b23 : i1
    %b25 = arith.cmpi eq, %gcb4, %gcb_lv : i64
    %b26 = arith.cmpi eq, %gcb4, %gcb_v : i64
    %b27 = arith.ori %b25, %b26 : i1
    %b28 = arith.cmpi eq, %gcb5, %gcb_v : i64
    %b29 = arith.cmpi eq, %gcb5, %gcb_t : i64
    %b30 = arith.ori %b28, %b29 : i1
    %b31 = arith.andi %b27, %b30 : i1
    %b32 = arith.cmpi eq, %gcb4, %gcb_lvt : i64
    %b33 = arith.cmpi eq, %gcb4, %gcb_t : i64
    %b34 = arith.ori %b32, %b33 : i1
    %b35 = arith.cmpi eq, %gcb5, %gcb_t : i64
    %b36 = arith.andi %b34, %b35 : i1
    // GB9, GB9a, GB9b: x (Extend | ZWJ), x SpacingMark, Prepend x.
    %b37 = arith.cmpi eq, %gcb5, %gcb_ex : i64
    %b38 = arith.cmpi eq, %gcb5, %gcb_zwj : i64
    %b39 = arith.cmpi eq, %gcb5, %gcb_sm : i64
    %b40 = arith.ori %b37, %b38 : i1
    %b41 = arith.ori %b40, %b39 : i1
    %b42 = arith.cmpi eq, %gcb4, %gcb_pp : i64
    %b43 = arith.ori %b24, %b31 : i1
    %b44 = arith.ori %b43, %b36 : i1
    %b45 = arith.ori %b44, %b41 : i1
    %b46 = arith.ori %b45, %b42 : i1
    // GB9c: \p{InCB=Linker} \p{InCB=Extend}* x \p{InCB=Consonant}.
    %incb47 = func.call @seg_field(%rb3, %incb_shift, %incb_mask) : (i64, i64, i64) -> i64
    %b48 = arith.cmpi eq, %incb47, %incb_consonant : i64
    %i49 = scf.if %b48 -> (i1) {
      %w53:3 = func.call @seg_walk(%buf, %len, %q, %incb_shift, %incb_mask, %incb_extend, %incb_extend) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> (i64, i64, i64)
      %incb54 = func.call @seg_field(%w53#1, %incb_shift, %incb_mask) : (i64, i64, i64) -> i64
      %b55 = arith.cmpi sge, %w53#0, %c0 : i64
      %b56 = arith.cmpi eq, %incb54, %incb_linker : i64
      %b57 = arith.andi %b55, %b56 : i1
      scf.yield %b57 : i1
    } else {
      scf.yield %false : i1
    }
    // GB11: \p{Extended_Pictographic} Extend* ZWJ x \p{Extended_Pictographic}.
    %extpict58 = func.call @seg_field(%rb3, %extpict_shift, %extpict_mask) : (i64, i64, i64) -> i64
    %b59 = arith.cmpi ne, %extpict58, %c0 : i64
    %b60 = arith.cmpi eq, %gcb4, %gcb_zwj : i64
    %b61 = arith.andi %b60, %b59 : i1
    %i62 = scf.if %b61 -> (i1) {
      %w66:3 = func.call @seg_walk(%buf, %len, %p1, %gcb_shift, %gcb_mask, %gcb_ex, %gcb_ex) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> (i64, i64, i64)
      %extpict67 = func.call @seg_field(%w66#1, %extpict_shift, %extpict_mask) : (i64, i64, i64) -> i64
      %b68 = arith.cmpi ne, %extpict67, %c0 : i64
      %b69 = arith.cmpi sge, %w66#0, %c0 : i64
      %b70 = arith.andi %b69, %b68 : i1
      scf.yield %b70 : i1
    } else {
      scf.yield %false : i1
    }
    // GB12, GB13: no break inside a pair of regional indicators (odd count
    // of RI before the position).
    %b71 = arith.cmpi eq, %gcb4, %gcb_ri : i64
    %b72 = arith.cmpi eq, %gcb5, %gcb_ri : i64
    %b73 = arith.andi %b71, %b72 : i1
    %i74 = scf.if %b73 -> (i1) {
      %w78:3 = func.call @seg_walk(%buf, %len, %q, %gcb_shift, %gcb_mask, %gcb_ri, %gcb_ri) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> (i64, i64, i64)
      %v79 = arith.andi %w78#2, %c1 : i64
      %b80 = arith.cmpi ne, %v79, %c0 : i64
      scf.yield %b80 : i1
    } else {
      scf.yield %false : i1
    }
    %b81 = arith.ori %b46, %i49 : i1
    %b82 = arith.ori %b81, %i62 : i1
    %b83 = arith.ori %b82, %i74 : i1
    %b84 = arith.xori %b83, %true : i1
    %s85 = arith.select %b15, %true, %b84 : i1
    %s86 = arith.select %b8, %false, %s85 : i1
    return %s86 : i1
  }

  // UAX #29 word boundary at byte q, 0 < q < len, q the start of a code
  // point: rules WB3-WB16 (WB1, WB2 and WB999 are the callers' ends and
  // default).  WB4 is applied by looking through Extend, Format and ZWJ to
  // the nearest other code points before (A, and Z before it) and after (C)
  // the position.
  func.func private @wb_is_boundary(%buf: !llvm.ptr, %len: i64, %q: i64) -> i1 {
    %wb_shift = layout.constant @UCD_WB_SHIFT
    %wb_mask = layout.constant @UCD_WB_MASK
    %wb_cr = layout.constant @UCD_WB_CR
    %wb_lf = layout.constant @UCD_WB_LF
    %wb_nl = layout.constant @UCD_WB_NL
    %extpict_shift = layout.constant @UCD_EXTPICT_SHIFT
    %extpict_mask = layout.constant @UCD_EXTPICT_MASK
    %c0 = arith.constant 0 : i64
    %wb_zwj = layout.constant @UCD_WB_ZWJ
    %wb_wsegspace = layout.constant @UCD_WB_WSegSpace
    %wb_extend = layout.constant @UCD_WB_Extend
    %wb_fo = layout.constant @UCD_WB_FO
    %c1 = arith.constant 1 : i64
    %false = arith.constant false
    %true = arith.constant true
    %cm1 = arith.constant -1 : i64
    %wb_le = layout.constant @UCD_WB_LE
    %wb_hl = layout.constant @UCD_WB_HL
    %wb_ml = layout.constant @UCD_WB_ML
    %wb_mb = layout.constant @UCD_WB_MB
    %wb_sq = layout.constant @UCD_WB_SQ
    %wb_dq = layout.constant @UCD_WB_DQ
    %wb_nu = layout.constant @UCD_WB_NU
    %wb_mn = layout.constant @UCD_WB_MN
    %wb_ka = layout.constant @UCD_WB_KA
    %wb_ex = layout.constant @UCD_WB_EX
    %wb_ri = layout.constant @UCD_WB_RI
    %p1 = func.call @utf8_prev(%buf, %len, %q) : (!llvm.ptr, i64, i64) -> i64
    %ra2 = func.call @seg_rec(%buf, %len, %p1) : (!llvm.ptr, i64, i64) -> i64
    %rb3 = func.call @seg_rec(%buf, %len, %q) : (!llvm.ptr, i64, i64) -> i64
    %wb4 = func.call @seg_field(%ra2, %wb_shift, %wb_mask) : (i64, i64, i64) -> i64
    %wb5 = func.call @seg_field(%rb3, %wb_shift, %wb_mask) : (i64, i64, i64) -> i64
    // WB3: CR x LF.  WB3a, WB3b: break around newlines (CR, LF, NL are
    // consecutive values).
    %b6 = arith.cmpi eq, %wb4, %wb_cr : i64
    %b7 = arith.cmpi eq, %wb5, %wb_lf : i64
    %b8 = arith.andi %b6, %b7 : i1
    %b9 = arith.cmpi sge, %wb4, %wb_cr : i64
    %b10 = arith.cmpi sle, %wb4, %wb_nl : i64
    %b11 = arith.andi %b9, %b10 : i1
    %b12 = arith.cmpi sge, %wb5, %wb_cr : i64
    %b13 = arith.cmpi sle, %wb5, %wb_nl : i64
    %b14 = arith.andi %b12, %b13 : i1
    %b15 = arith.ori %b11, %b14 : i1
    // WB3c: ZWJ x \p{Extended_Pictographic}.  WB3d: WSegSpace x WSegSpace.
    // WB4: x (Extend | Format | ZWJ).
    %extpict16 = func.call @seg_field(%rb3, %extpict_shift, %extpict_mask) : (i64, i64, i64) -> i64
    %b17 = arith.cmpi ne, %extpict16, %c0 : i64
    %b18 = arith.cmpi eq, %wb4, %wb_zwj : i64
    %b19 = arith.andi %b18, %b17 : i1
    %b20 = arith.cmpi eq, %wb4, %wb_wsegspace : i64
    %b21 = arith.cmpi eq, %wb5, %wb_wsegspace : i64
    %b22 = arith.andi %b20, %b21 : i1
    %b23 = arith.cmpi sge, %wb5, %wb_extend : i64
    %b24 = arith.cmpi sle, %wb5, %wb_fo : i64
    %b25 = arith.andi %b23, %b24 : i1
    %b26 = arith.ori %b8, %b19 : i1
    %b27 = arith.ori %b26, %b22 : i1
    %b28 = arith.ori %b27, %b25 : i1
    %slot = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %i29 = scf.if %b28 -> (i1) {
      scf.yield %false : i1
    } else {
      %wa33:3 = func.call @seg_walk(%buf, %len, %q, %wb_shift, %wb_mask, %wb_extend, %wb_fo) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> (i64, i64, i64)
      // Only ignorable code points before q, or a newline before them: they
      // are not attached to anything (WB4 does not apply after sot or a
      // newline), so WB999 breaks.
      %b34 = arith.cmpi slt, %wa33#0, %c0 : i64
      %wb35 = func.call @seg_field(%wa33#1, %wb_shift, %wb_mask) : (i64, i64, i64) -> i64
      %b36 = arith.cmpi sge, %wb35, %wb_cr : i64
      %b37 = arith.cmpi sle, %wb35, %wb_nl : i64
      %b38 = arith.andi %b36, %b37 : i1
      %b39 = arith.ori %b34, %b38 : i1
      %i40 = scf.if %b39 -> (i1) {
        scf.yield %true : i1
      } else {
        %nq41 = func.call @utf8_next(%buf, %len, %q, %slot) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
        %wc44:2 = func.call @seg_walk_fwd(%buf, %len, %nq41, %wb_shift, %wb_mask, %wb_extend, %wb_fo) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> (i64, i64)
        %wb45 = func.call @seg_field(%wc44#1, %wb_shift, %wb_mask) : (i64, i64, i64) -> i64
        %b46 = arith.cmpi slt, %wc44#0, %c0 : i64
        %s47 = arith.select %b46, %cm1, %wb45 : i64
        %wz51:3 = func.call @seg_walk(%buf, %len, %wa33#0, %wb_shift, %wb_mask, %wb_extend, %wb_fo) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> (i64, i64, i64)
        %wb52 = func.call @seg_field(%wz51#1, %wb_shift, %wb_mask) : (i64, i64, i64) -> i64
        %b53 = arith.cmpi slt, %wz51#0, %c0 : i64
        %s54 = arith.select %b53, %cm1, %wb52 : i64
        // WB5-WB7c: letters, across MidLetter/MidNumLet/Single_Quote, Hebrew
        // quotes.
        %b55 = arith.cmpi eq, %wb35, %wb_le : i64
        %b56 = arith.cmpi eq, %wb35, %wb_hl : i64
        %b57 = arith.ori %b55, %b56 : i1
        %b58 = arith.cmpi eq, %wb5, %wb_le : i64
        %b59 = arith.cmpi eq, %wb5, %wb_hl : i64
        %b60 = arith.ori %b58, %b59 : i1
        %b61 = arith.andi %b57, %b60 : i1
        %b62 = arith.cmpi eq, %wb35, %wb_le : i64
        %b63 = arith.cmpi eq, %wb35, %wb_hl : i64
        %b64 = arith.ori %b62, %b63 : i1
        %b65 = arith.cmpi eq, %wb5, %wb_ml : i64
        %b66 = arith.cmpi eq, %wb5, %wb_mb : i64
        %b67 = arith.cmpi eq, %wb5, %wb_sq : i64
        %b68 = arith.ori %b65, %b66 : i1
        %b69 = arith.ori %b68, %b67 : i1
        %b70 = arith.cmpi eq, %s47, %wb_le : i64
        %b71 = arith.cmpi eq, %s47, %wb_hl : i64
        %b72 = arith.ori %b70, %b71 : i1
        %b73 = arith.andi %b64, %b69 : i1
        %b74 = arith.andi %b73, %b72 : i1
        %b75 = arith.cmpi eq, %s54, %wb_le : i64
        %b76 = arith.cmpi eq, %s54, %wb_hl : i64
        %b77 = arith.ori %b75, %b76 : i1
        %b78 = arith.cmpi eq, %wb35, %wb_ml : i64
        %b79 = arith.cmpi eq, %wb35, %wb_mb : i64
        %b80 = arith.cmpi eq, %wb35, %wb_sq : i64
        %b81 = arith.ori %b78, %b79 : i1
        %b82 = arith.ori %b81, %b80 : i1
        %b83 = arith.cmpi eq, %wb5, %wb_le : i64
        %b84 = arith.cmpi eq, %wb5, %wb_hl : i64
        %b85 = arith.ori %b83, %b84 : i1
        %b86 = arith.andi %b77, %b82 : i1
        %b87 = arith.andi %b86, %b85 : i1
        %b88 = arith.cmpi eq, %wb35, %wb_hl : i64
        %b89 = arith.cmpi eq, %wb5, %wb_sq : i64
        %b90 = arith.andi %b88, %b89 : i1
        %b91 = arith.cmpi eq, %wb35, %wb_hl : i64
        %b92 = arith.cmpi eq, %wb5, %wb_dq : i64
        %b93 = arith.cmpi eq, %s47, %wb_hl : i64
        %b94 = arith.andi %b91, %b92 : i1
        %b95 = arith.andi %b94, %b93 : i1
        %b96 = arith.cmpi eq, %s54, %wb_hl : i64
        %b97 = arith.cmpi eq, %wb35, %wb_dq : i64
        %b98 = arith.cmpi eq, %wb5, %wb_hl : i64
        %b99 = arith.andi %b96, %b97 : i1
        %b100 = arith.andi %b99, %b98 : i1
        // WB8-WB12: digits, letters next to digits, numbers with separators.
        %b101 = arith.cmpi eq, %wb35, %wb_nu : i64
        %b102 = arith.cmpi eq, %wb5, %wb_nu : i64
        %b103 = arith.andi %b101, %b102 : i1
        %b104 = arith.cmpi eq, %wb35, %wb_le : i64
        %b105 = arith.cmpi eq, %wb35, %wb_hl : i64
        %b106 = arith.ori %b104, %b105 : i1
        %b107 = arith.cmpi eq, %wb5, %wb_nu : i64
        %b108 = arith.andi %b106, %b107 : i1
        %b109 = arith.cmpi eq, %wb35, %wb_nu : i64
        %b110 = arith.cmpi eq, %wb5, %wb_le : i64
        %b111 = arith.cmpi eq, %wb5, %wb_hl : i64
        %b112 = arith.ori %b110, %b111 : i1
        %b113 = arith.andi %b109, %b112 : i1
        %b114 = arith.cmpi eq, %s54, %wb_nu : i64
        %b115 = arith.cmpi eq, %wb35, %wb_mn : i64
        %b116 = arith.cmpi eq, %wb35, %wb_mb : i64
        %b117 = arith.cmpi eq, %wb35, %wb_sq : i64
        %b118 = arith.ori %b115, %b116 : i1
        %b119 = arith.ori %b118, %b117 : i1
        %b120 = arith.cmpi eq, %wb5, %wb_nu : i64
        %b121 = arith.andi %b114, %b119 : i1
        %b122 = arith.andi %b121, %b120 : i1
        %b123 = arith.cmpi eq, %wb35, %wb_nu : i64
        %b124 = arith.cmpi eq, %wb5, %wb_mn : i64
        %b125 = arith.cmpi eq, %wb5, %wb_mb : i64
        %b126 = arith.cmpi eq, %wb5, %wb_sq : i64
        %b127 = arith.ori %b124, %b125 : i1
        %b128 = arith.ori %b127, %b126 : i1
        %b129 = arith.cmpi eq, %s47, %wb_nu : i64
        %b130 = arith.andi %b123, %b128 : i1
        %b131 = arith.andi %b130, %b129 : i1
        // WB13-WB13b: Katakana, ExtendNumLet.
        %b132 = arith.cmpi eq, %wb35, %wb_ka : i64
        %b133 = arith.cmpi eq, %wb5, %wb_ka : i64
        %b134 = arith.andi %b132, %b133 : i1
        %b135 = arith.cmpi eq, %wb35, %wb_le : i64
        %b136 = arith.cmpi eq, %wb35, %wb_hl : i64
        %b137 = arith.cmpi eq, %wb35, %wb_nu : i64
        %b138 = arith.cmpi eq, %wb35, %wb_ka : i64
        %b139 = arith.cmpi eq, %wb35, %wb_ex : i64
        %b140 = arith.ori %b135, %b136 : i1
        %b141 = arith.ori %b140, %b137 : i1
        %b142 = arith.ori %b141, %b138 : i1
        %b143 = arith.ori %b142, %b139 : i1
        %b144 = arith.cmpi eq, %wb5, %wb_ex : i64
        %b145 = arith.andi %b143, %b144 : i1
        %b146 = arith.cmpi eq, %wb35, %wb_ex : i64
        %b147 = arith.cmpi eq, %wb5, %wb_le : i64
        %b148 = arith.cmpi eq, %wb5, %wb_hl : i64
        %b149 = arith.cmpi eq, %wb5, %wb_nu : i64
        %b150 = arith.cmpi eq, %wb5, %wb_ka : i64
        %b151 = arith.ori %b147, %b148 : i1
        %b152 = arith.ori %b151, %b149 : i1
        %b153 = arith.ori %b152, %b150 : i1
        %b154 = arith.andi %b146, %b153 : i1
        %b155 = arith.ori %b61, %b74 : i1
        %b156 = arith.ori %b155, %b87 : i1
        %b157 = arith.ori %b156, %b90 : i1
        %b158 = arith.ori %b157, %b95 : i1
        %b159 = arith.ori %b158, %b100 : i1
        %b160 = arith.ori %b159, %b103 : i1
        %b161 = arith.ori %b160, %b108 : i1
        %b162 = arith.ori %b161, %b113 : i1
        %b163 = arith.ori %b162, %b122 : i1
        %b164 = arith.ori %b163, %b131 : i1
        %b165 = arith.ori %b164, %b134 : i1
        %b166 = arith.ori %b165, %b145 : i1
        %b167 = arith.ori %b166, %b154 : i1
        // WB15, WB16: regional indicator pairs (odd count of RI, ignoring
        // Extend/Format/ZWJ, before the position).
        %b168 = arith.cmpi eq, %wb35, %wb_ri : i64
        %b169 = arith.cmpi eq, %wb5, %wb_ri : i64
        %b170 = arith.andi %b168, %b169 : i1
        %i171 = scf.if %b170 -> (i1) {
          %ri:2 = scf.while (%i = %wa33#0, %n = %c0) : (i64, i64) -> (i64, i64) {
            %wr175:3 = func.call @seg_walk(%buf, %len, %i, %wb_shift, %wb_mask, %wb_extend, %wb_fo) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> (i64, i64, i64)
            %wb176 = func.call @seg_field(%wr175#1, %wb_shift, %wb_mask) : (i64, i64, i64) -> i64
            %b177 = arith.cmpi sge, %wr175#0, %c0 : i64
            %b178 = arith.cmpi eq, %wb176, %wb_ri : i64
            %b179 = arith.andi %b177, %b178 : i1
            scf.condition(%b179) %wr175#0, %n : i64, i64
          } do {
          ^bb0(%j: i64, %k: i64):
            %k1 = arith.addi %k, %c1 : i64
            scf.yield %j, %k1 : i64, i64
          }
          // A itself is the first RI; %ri#1 counts the ones before it.
          %v180 = arith.andi %ri#1, %c1 : i64
          %b181 = arith.cmpi eq, %v180, %c0 : i64
          scf.yield %b181 : i1
        } else {
          scf.yield %false : i1
        }
        %b182 = arith.ori %b167, %i171 : i1
        %b183 = arith.xori %b182, %true : i1
        scf.yield %b183 : i1
      }
      scf.yield %i40 : i1
    }
    %b184 = arith.xori %b8, %true : i1
    %b185 = arith.andi %b15, %b184 : i1
    %s186 = arith.select %b185, %true, %i29 : i1
    return %s186 : i1
  }

  func.func @gc_next(%buf: !llvm.ptr, %len: i64, %pos: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %true = arith.constant true
    %false = arith.constant false
    %slot = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %b1 = arith.cmpi sge, %pos, %len : i64
    %i2 = scf.if %b1 -> (i64) {
      scf.yield %len : i64
    } else {
      %first = func.call @utf8_next(%buf, %len, %pos, %slot) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
      %w = scf.while (%i = %first) : (i64) -> i64 {
        %b3 = arith.cmpi slt, %i, %len : i64
        %i4 = scf.if %b3 -> (i1) {
          %bd5 = func.call @gc_is_boundary(%buf, %len, %i) : (!llvm.ptr, i64, i64) -> i1
          %b6 = arith.xori %bd5, %true : i1
          scf.yield %b6 : i1
        } else {
          scf.yield %false : i1
        }
        scf.condition(%i4) %i : i64
      } do {
      ^bb0(%j: i64):
        %nx = func.call @utf8_next(%buf, %len, %j, %slot) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
        scf.yield %nx : i64
      }
      %b7 = arith.cmpi slt, %w, %len : i64
      %s8 = arith.select %b7, %w, %len : i64
      scf.yield %s8 : i64
    }
    return %i2 : i64
  }

  func.func @gc_prev(%buf: !llvm.ptr, %len: i64, %pos: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %true = arith.constant true
    %false = arith.constant false
    %slot = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %b1 = arith.cmpi sle, %pos, %c0 : i64
    %i2 = scf.if %b1 -> (i64) {
      scf.yield %c0 : i64
    } else {
      %first = func.call @utf8_prev(%buf, %len, %pos) : (!llvm.ptr, i64, i64) -> i64
      %w = scf.while (%i = %first) : (i64) -> i64 {
        %b3 = arith.cmpi sgt, %i, %c0 : i64
        %i4 = scf.if %b3 -> (i1) {
          %bd5 = func.call @gc_is_boundary(%buf, %len, %i) : (!llvm.ptr, i64, i64) -> i1
          %b6 = arith.xori %bd5, %true : i1
          scf.yield %b6 : i1
        } else {
          scf.yield %false : i1
        }
        scf.condition(%i4) %i : i64
      } do {
      ^bb0(%j: i64):
        %pv = func.call @utf8_prev(%buf, %len, %j) : (!llvm.ptr, i64, i64) -> i64
        scf.yield %pv : i64
      }
      scf.yield %w : i64
    }
    return %i2 : i64
  }

  func.func @wb_next(%buf: !llvm.ptr, %len: i64, %pos: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %true = arith.constant true
    %false = arith.constant false
    %slot = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %b1 = arith.cmpi sge, %pos, %len : i64
    %i2 = scf.if %b1 -> (i64) {
      scf.yield %len : i64
    } else {
      %first = func.call @utf8_next(%buf, %len, %pos, %slot) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
      %w = scf.while (%i = %first) : (i64) -> i64 {
        %b3 = arith.cmpi slt, %i, %len : i64
        %i4 = scf.if %b3 -> (i1) {
          %bd5 = func.call @wb_is_boundary(%buf, %len, %i) : (!llvm.ptr, i64, i64) -> i1
          %b6 = arith.xori %bd5, %true : i1
          scf.yield %b6 : i1
        } else {
          scf.yield %false : i1
        }
        scf.condition(%i4) %i : i64
      } do {
      ^bb0(%j: i64):
        %nx = func.call @utf8_next(%buf, %len, %j, %slot) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
        scf.yield %nx : i64
      }
      %b7 = arith.cmpi slt, %w, %len : i64
      %s8 = arith.select %b7, %w, %len : i64
      scf.yield %s8 : i64
    }
    return %i2 : i64
  }

  func.func @wb_prev(%buf: !llvm.ptr, %len: i64, %pos: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %true = arith.constant true
    %false = arith.constant false
    %slot = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %b1 = arith.cmpi sle, %pos, %c0 : i64
    %i2 = scf.if %b1 -> (i64) {
      scf.yield %c0 : i64
    } else {
      %first = func.call @utf8_prev(%buf, %len, %pos) : (!llvm.ptr, i64, i64) -> i64
      %w = scf.while (%i = %first) : (i64) -> i64 {
        %b3 = arith.cmpi sgt, %i, %c0 : i64
        %i4 = scf.if %b3 -> (i1) {
          %bd5 = func.call @wb_is_boundary(%buf, %len, %i) : (!llvm.ptr, i64, i64) -> i1
          %b6 = arith.xori %bd5, %true : i1
          scf.yield %b6 : i1
        } else {
          scf.yield %false : i1
        }
        scf.condition(%i4) %i : i64
      } do {
      ^bb0(%j: i64):
        %pv = func.call @utf8_prev(%buf, %len, %j) : (!llvm.ptr, i64, i64) -> i64
        scf.yield %pv : i64
      }
      scf.yield %w : i64
    }
    return %i2 : i64
  }

  func.func @wb_is_word(%buf: !llvm.ptr, %len: i64, %start: i64, %end: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %false = arith.constant false
    %true = arith.constant true
    %gc_shift = layout.constant @UCD_GC_SHIFT
    %gc_mask = layout.constant @UCD_GC_MASK
    %gc_lo = layout.constant @UCD_GC_Lo
    %gc_nd = layout.constant @UCD_GC_Nd
    %gc_no = layout.constant @UCD_GC_No
    %slot = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %w:2 = scf.while (%i = %start, %hit = %false) : (i64, i1) -> (i64, i1) {
      %b1 = arith.cmpi slt, %i, %end : i64
      %b2 = arith.xori %hit, %true : i1
      %b3 = arith.andi %b1, %b2 : i1
      scf.condition(%b3) %i, %hit : i64, i1
    } do {
    ^bb0(%j: i64, %h: i1):
      %nx = func.call @utf8_next(%buf, %len, %j, %slot) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
      %cp = llvm.load %slot : !llvm.ptr -> i64
      %rec4 = func.call @ucd_props(%cp) : (i64) -> i64
      %gc5 = func.call @seg_field(%rec4, %gc_shift, %gc_mask) : (i64, i64, i64) -> i64
      // Letters (Lu..Lo, ideographs are Lo) and numbers (Nd..No).
      %b6 = arith.cmpi sle, %gc5, %gc_lo : i64
      %b7 = arith.cmpi sge, %gc5, %gc_nd : i64
      %b8 = arith.cmpi sle, %gc5, %gc_no : i64
      %b9 = arith.andi %b7, %b8 : i1
      %b10 = arith.ori %b6, %b9 : i1
      scf.yield %nx, %b10 : i64, i1
    }
    return %w#1 : i1
  }
}
