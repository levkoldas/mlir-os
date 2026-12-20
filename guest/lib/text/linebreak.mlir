// Unicode line breaking (UAX #14 "Unicode Line Breaking Algorithm",
// revision 57 for Unicode 18.0.0): the default algorithm, rules LB1-LB31
// with the tailorable rules at their defaults, including LB8a (ZWJ), LB9 /
// LB10 (combining sequences), LB15a-LB15d (quotation marks, IS), LB19a
// (East Asian context of unresolved quotation marks), LB20a (word-initial
// hyphens), LB21a/LB21b (Hebrew), LB25 (numbers, the rule's regular
// expression form), LB28a (Brahmic orthographic syllables with U+25CC),
// LB30 (non-East-Asian parentheses), LB30a (regional indicator pairs) and
// LB30b (emoji modifiers, unassigned Extended_Pictographic).  LB1 resolves
// AI, SG and XX to AL, SA to CM or AL by General_Category and CJ to NS.
//
// One left-to-right pass over the items of LB9 (a code point and its
// trailing CM/ZWJ): a window of five items (Z, A | B, C, D) around the
// position before B carries the right context the rules look ahead to
// (LB15b, LB15c, LB19a, LB25, LB28a need up to two items), and a few state
// values carry the unbounded left context (the last non-SP item for LB8,
// LB14, LB15a, LB16, LB17; the LB25 number state; the parity of the RI
// run).  Each position is then decided by evaluating the rules in order.
// The official LineBreakTest passes in full
// (guest/test/lib/text/linebreak_test.mlir).
//
// API:
//   lb_breaks(buf, len, out) -> 0
//       out[i], for every byte offset 0 <= i <= len (len + 1 bytes): 0 no
//       break before i, 1 break allowed, 2 mandatory break; offsets that
//       do not start a code point (or lie inside an LB9 item) are 0, out[0]
//       is 0 (LB2) and out[len] is 2 (LB3).  Ill-formed UTF-8 is U+FFFD.
//
// Complexity: O(len) time (each code point is decoded and looked up once
// for its item), O(1) space beyond out.
module {
  func.func private @utf8_next(!llvm.ptr, i64, i64, !llvm.ptr) -> i64
  func.func private @ucd_props(i64) -> i64

  // LB1: the line break class of a record with AI, SG and XX resolved to AL,
  // SA to CM (General_Category Mn or Mc) or AL, and CJ to NS.
  func.func private @lb_class(%rec: i64) -> i64 {
    %lb_shift = layout.constant @UCD_LB_SHIFT
    %lb_mask = layout.constant @UCD_LB_MASK
    %gc_shift = layout.constant @UCD_GC_SHIFT
    %gc_mask = layout.constant @UCD_GC_MASK
    %lb_ai = layout.constant @UCD_LB_AI
    %lb_sg = layout.constant @UCD_LB_SG
    %lb_xx = layout.constant @UCD_LB_XX
    %lb_sa = layout.constant @UCD_LB_SA
    %gc_mn = layout.constant @UCD_GC_Mn
    %gc_mc = layout.constant @UCD_GC_Mc
    %lb_cm = layout.constant @UCD_LB_CM
    %lb_al = layout.constant @UCD_LB_AL
    %lb_cj = layout.constant @UCD_LB_CJ
    %lb_ns = layout.constant @UCD_LB_NS
    %v1 = arith.shrui %rec, %lb_shift : i64
    %lb2 = arith.andi %v1, %lb_mask : i64
    %v3 = arith.shrui %rec, %gc_shift : i64
    %gc4 = arith.andi %v3, %gc_mask : i64
    %b5 = arith.cmpi eq, %lb2, %lb_ai : i64
    %b6 = arith.cmpi eq, %lb2, %lb_sg : i64
    %b7 = arith.cmpi eq, %lb2, %lb_xx : i64
    %b8 = arith.ori %b5, %b6 : i1
    %b9 = arith.ori %b8, %b7 : i1
    %b10 = arith.cmpi eq, %lb2, %lb_sa : i64
    %b11 = arith.cmpi eq, %gc4, %gc_mn : i64
    %b12 = arith.cmpi eq, %gc4, %gc_mc : i64
    %b13 = arith.ori %b11, %b12 : i1
    %s14 = arith.select %b13, %lb_cm, %lb_al : i64
    %b15 = arith.cmpi eq, %lb2, %lb_cj : i64
    %s16 = arith.select %b9, %lb_al, %lb2 : i64
    %s17 = arith.select %b10, %s14, %s16 : i64
    %s18 = arith.select %b15, %lb_ns, %s17 : i64
    return %s18 : i64
  }

  // The item starting at pos (LB9, LB10): its code point plus the CM and ZWJ
  // that follow when it is not BK, CR, LF, NL, SP or ZW.  Returns (end, class,
  // flags); a CM or ZWJ that starts an item is AL with the properties of
  // U+0041 (LB10).  At the end of the text: (len, -1, 0).
  func.func private @lb_item(%buf: !llvm.ptr, %len: i64, %pos: i64) -> (i64, i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %ea_shift = layout.constant @UCD_EA_SHIFT
    %ea_mask = layout.constant @UCD_EA_MASK
    %ea_f = layout.constant @UCD_EA_F
    %ea_w = layout.constant @UCD_EA_W
    %ea_h = layout.constant @UCD_EA_H
    %gc_shift = layout.constant @UCD_GC_SHIFT
    %gc_mask = layout.constant @UCD_GC_MASK
    %gc_pi = layout.constant @UCD_GC_Pi
    %gc_pf = layout.constant @UCD_GC_Pf
    %c9676 = arith.constant 9676 : i64
    %extpict_shift = layout.constant @UCD_EXTPICT_SHIFT
    %extpict_mask = layout.constant @UCD_EXTPICT_MASK
    %gc_cn = layout.constant @UCD_GC_Cn
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %lb_bk = layout.constant @UCD_LB_BK
    %lb_cr = layout.constant @UCD_LB_CR
    %lb_lf = layout.constant @UCD_LB_LF
    %lb_nl = layout.constant @UCD_LB_NL
    %lb_sp = layout.constant @UCD_LB_SP
    %lb_zw = layout.constant @UCD_LB_ZW
    %true = arith.constant true
    %lb_zwj = layout.constant @UCD_LB_ZWJ
    %lb_cm = layout.constant @UCD_LB_CM
    %false = arith.constant false
    %lb_al = layout.constant @UCD_LB_AL
    %c32 = arith.constant 32 : i64
    %slot = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %b1 = arith.cmpi sge, %pos, %len : i64
    %i2:3 = scf.if %b1 -> (i64, i64, i64) {
      scf.yield %len, %cm1, %c0 : i64, i64, i64
    } else {
      %nx3 = func.call @utf8_next(%buf, %len, %pos, %slot) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
      %cp = llvm.load %slot : !llvm.ptr -> i64
      %rec4 = func.call @ucd_props(%cp) : (i64) -> i64
      %cls5 = func.call @lb_class(%rec4) : (i64) -> i64
      // Flags: LB_EA (East_Asian_Width F, W or H), LB_PI / LB_PF (initial /
      // final punctuation), LB_DOTTED (U+25CC, LB28a), LB_XPCN
      // (Extended_Pictographic and unassigned, LB30b), LB_ZWJ (ends in ZWJ).
      %v6 = arith.shrui %rec4, %ea_shift : i64
      %ea7 = arith.andi %v6, %ea_mask : i64
      %b8 = arith.cmpi eq, %ea7, %ea_f : i64
      %b9 = arith.cmpi eq, %ea7, %ea_w : i64
      %b10 = arith.cmpi eq, %ea7, %ea_h : i64
      %b11 = arith.ori %b8, %b9 : i1
      %b12 = arith.ori %b11, %b10 : i1
      %v13 = arith.shrui %rec4, %gc_shift : i64
      %gc14 = arith.andi %v13, %gc_mask : i64
      %b15 = arith.cmpi eq, %gc14, %gc_pi : i64
      %b16 = arith.cmpi eq, %gc14, %gc_pf : i64
      %b17 = arith.cmpi eq, %cp, %c9676 : i64
      %v18 = arith.shrui %rec4, %extpict_shift : i64
      %extpict19 = arith.andi %v18, %extpict_mask : i64
      %b20 = arith.cmpi ne, %extpict19, %c0 : i64
      %b21 = arith.cmpi eq, %gc14, %gc_cn : i64
      %b22 = arith.andi %b20, %b21 : i1
      %s23 = arith.select %b12, %c1, %c0 : i64
      %v24 = arith.ori %c0, %s23 : i64
      %s25 = arith.select %b15, %c2, %c0 : i64
      %v26 = arith.ori %v24, %s25 : i64
      %s27 = arith.select %b16, %c4, %c0 : i64
      %v28 = arith.ori %v26, %s27 : i64
      %s29 = arith.select %b17, %c8, %c0 : i64
      %v30 = arith.ori %v28, %s29 : i64
      %s31 = arith.select %b22, %c16, %c0 : i64
      %v32 = arith.ori %v30, %s31 : i64
      %b33 = arith.cmpi eq, %cls5, %lb_bk : i64
      %b34 = arith.cmpi eq, %cls5, %lb_cr : i64
      %b35 = arith.cmpi eq, %cls5, %lb_lf : i64
      %b36 = arith.cmpi eq, %cls5, %lb_nl : i64
      %b37 = arith.cmpi eq, %cls5, %lb_sp : i64
      %b38 = arith.cmpi eq, %cls5, %lb_zw : i64
      %b39 = arith.ori %b33, %b34 : i1
      %b40 = arith.ori %b39, %b35 : i1
      %b41 = arith.ori %b40, %b36 : i1
      %b42 = arith.ori %b41, %b37 : i1
      %b43 = arith.ori %b42, %b38 : i1
      %b44 = arith.xori %b43, %true : i1
      %b45 = arith.cmpi eq, %cls5, %lb_zwj : i64
      %m:2 = scf.while (%i = %nx3, %z = %b45) : (i64, i1) -> (i64, i1) {
        %b46 = arith.cmpi slt, %i, %len : i64
        %i47:3 = scf.if %b46 -> (i1, i64, i1) {
          %nx48 = func.call @utf8_next(%buf, %len, %i, %slot) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
          %cp2 = llvm.load %slot : !llvm.ptr -> i64
          %rec49 = func.call @ucd_props(%cp2) : (i64) -> i64
          %cls50 = func.call @lb_class(%rec49) : (i64) -> i64
          %b51 = arith.cmpi eq, %cls50, %lb_cm : i64
          %b52 = arith.cmpi eq, %cls50, %lb_zwj : i64
          %b53 = arith.ori %b51, %b52 : i1
          %b54 = arith.andi %b44, %b53 : i1
          %s55 = arith.select %b54, %nx48, %i : i64
          %b56 = arith.cmpi eq, %cls50, %lb_zwj : i64
          %s57 = arith.select %b54, %b56, %z : i1
          scf.yield %b54, %s55, %s57 : i1, i64, i1
        } else {
          scf.yield %false, %i, %z : i1, i64, i1
        }
        scf.condition(%i47#0) %i47#1, %i47#2 : i64, i1
      } do {
      ^bb0(%j: i64, %zz: i1):
        scf.yield %j, %zz : i64, i1
      }
      %b58 = arith.cmpi eq, %cls5, %lb_cm : i64
      %b59 = arith.cmpi eq, %cls5, %lb_zwj : i64
      %b60 = arith.ori %b58, %b59 : i1
      %s61 = arith.select %b60, %lb_al, %cls5 : i64
      %s62 = arith.select %b60, %c0, %v32 : i64
      %s63 = arith.select %m#1, %c32, %c0 : i64
      %v64 = arith.ori %s62, %s63 : i64
      scf.yield %m#0, %s61, %v64 : i64, i64, i64
    }
    return %i2#0, %i2#1, %i2#2 : i64, i64, i64
  }

  // The break before item B (LB4-LB31): 0 none, 1 allowed, 2 mandatory.
  // A precedes B, Z precedes A (-1 at the start of the text), C and D follow B
  // (-1 at the end); each with its class and flags.  ln is the class of the
  // last item before B that is not SP (A or the item before A's spaces) and
  // lnpi whether that item is an initial quotation mark LB15a applies to;
  // num is A's number state (1: NU (SY | IS)*, 2: followed by CL or CP), riodd
  // whether A ends an odd run of RI.  The rules are evaluated in order: the
  // first that applies decides.
  func.func private @lb_rule(%a: i64, %af: i64, %z: i64, %zf: i64, %b: i64, %bf: i64, %c: i64, %cf: i64, %d: i64, %ln: i64, %lnpi: i1, %num: i64, %riodd: i1) -> i64 {
    %lb_bk = layout.constant @UCD_LB_BK
    %lb_cr = layout.constant @UCD_LB_CR
    %lb_lf = layout.constant @UCD_LB_LF
    %lb_nl = layout.constant @UCD_LB_NL
    %lb_sp = layout.constant @UCD_LB_SP
    %lb_zw = layout.constant @UCD_LB_ZW
    %c32 = arith.constant 32 : i64
    %c0 = arith.constant 0 : i64
    %lb_wj = layout.constant @UCD_LB_WJ
    %lb_gl = layout.constant @UCD_LB_GL
    %lb_hy = layout.constant @UCD_LB_HY
    %lb_hh = layout.constant @UCD_LB_HH
    %true = arith.constant true
    %lb_cl = layout.constant @UCD_LB_CL
    %lb_cp = layout.constant @UCD_LB_CP
    %lb_ex = layout.constant @UCD_LB_EX
    %lb_sy = layout.constant @UCD_LB_SY
    %lb_op = layout.constant @UCD_LB_OP
    %lb_qu = layout.constant @UCD_LB_QU
    %c4 = arith.constant 4 : i64
    %cm1 = arith.constant -1 : i64
    %lb_is = layout.constant @UCD_LB_IS
    %lb_nu = layout.constant @UCD_LB_NU
    %lb_ns = layout.constant @UCD_LB_NS
    %lb_b2 = layout.constant @UCD_LB_B2
    %c2 = arith.constant 2 : i64
    %c1 = arith.constant 1 : i64
    %lb_cb = layout.constant @UCD_LB_CB
    %lb_al = layout.constant @UCD_LB_AL
    %lb_hl = layout.constant @UCD_LB_HL
    %lb_ba = layout.constant @UCD_LB_BA
    %lb_bb = layout.constant @UCD_LB_BB
    %lb_in = layout.constant @UCD_LB_IN
    %lb_pr = layout.constant @UCD_LB_PR
    %lb_id = layout.constant @UCD_LB_ID
    %lb_eb = layout.constant @UCD_LB_EB
    %lb_em = layout.constant @UCD_LB_EM
    %lb_po = layout.constant @UCD_LB_PO
    %lb_jl = layout.constant @UCD_LB_JL
    %lb_jv = layout.constant @UCD_LB_JV
    %lb_h2 = layout.constant @UCD_LB_H2
    %lb_h3 = layout.constant @UCD_LB_H3
    %lb_jt = layout.constant @UCD_LB_JT
    %lb_ap = layout.constant @UCD_LB_AP
    %lb_ak = layout.constant @UCD_LB_AK
    %lb_as = layout.constant @UCD_LB_AS
    %c8 = arith.constant 8 : i64
    %lb_vf = layout.constant @UCD_LB_VF
    %lb_vi = layout.constant @UCD_LB_VI
    %lb_ri = layout.constant @UCD_LB_RI
    %c16 = arith.constant 16 : i64
    // LB4, LB5: hard breaks.
    %b1 = arith.cmpi eq, %a, %lb_bk : i64
    %b2 = arith.cmpi eq, %a, %lb_cr : i64
    %b3 = arith.cmpi eq, %b, %lb_lf : i64
    %b4 = arith.andi %b2, %b3 : i1
    %b5 = arith.cmpi eq, %a, %lb_cr : i64
    %b6 = arith.cmpi eq, %a, %lb_lf : i64
    %b7 = arith.cmpi eq, %a, %lb_nl : i64
    %b8 = arith.ori %b5, %b6 : i1
    %b9 = arith.ori %b8, %b7 : i1
    // LB6, LB7: no break before hard breaks, spaces, ZW.
    %b10 = arith.cmpi eq, %b, %lb_bk : i64
    %b11 = arith.cmpi eq, %b, %lb_cr : i64
    %b12 = arith.cmpi eq, %b, %lb_lf : i64
    %b13 = arith.cmpi eq, %b, %lb_nl : i64
    %b14 = arith.ori %b10, %b11 : i1
    %b15 = arith.ori %b14, %b12 : i1
    %b16 = arith.ori %b15, %b13 : i1
    %b17 = arith.cmpi eq, %b, %lb_sp : i64
    %b18 = arith.cmpi eq, %b, %lb_zw : i64
    %b19 = arith.ori %b17, %b18 : i1
    // LB8: ZW SP* /.  LB8a: ZWJ x.
    %b20 = arith.cmpi eq, %ln, %lb_zw : i64
    %v21 = arith.andi %af, %c32 : i64
    %b22 = arith.cmpi ne, %v21, %c0 : i64
    // LB11, LB12, LB12a: WJ, GL.
    %b23 = arith.cmpi eq, %a, %lb_wj : i64
    %b24 = arith.cmpi eq, %b, %lb_wj : i64
    %b25 = arith.ori %b23, %b24 : i1
    %b26 = arith.cmpi eq, %a, %lb_gl : i64
    %b27 = arith.cmpi eq, %b, %lb_gl : i64
    %b28 = arith.cmpi eq, %a, %lb_sp : i64
    %b29 = arith.cmpi eq, %a, %lb_hy : i64
    %b30 = arith.cmpi eq, %a, %lb_hh : i64
    %b31 = arith.ori %b28, %b29 : i1
    %b32 = arith.ori %b31, %b30 : i1
    %b33 = arith.xori %b32, %true : i1
    %b34 = arith.andi %b27, %b33 : i1
    // LB13, LB14: x CL/CP/EX/SY; OP SP* x.
    %b35 = arith.cmpi eq, %b, %lb_cl : i64
    %b36 = arith.cmpi eq, %b, %lb_cp : i64
    %b37 = arith.cmpi eq, %b, %lb_ex : i64
    %b38 = arith.cmpi eq, %b, %lb_sy : i64
    %b39 = arith.ori %b35, %b36 : i1
    %b40 = arith.ori %b39, %b37 : i1
    %b41 = arith.ori %b40, %b38 : i1
    %b42 = arith.cmpi eq, %ln, %lb_op : i64
    // LB15a-LB15d: quotation marks and IS.
    %b43 = arith.cmpi eq, %b, %lb_qu : i64
    %v44 = arith.andi %bf, %c4 : i64
    %b45 = arith.cmpi ne, %v44, %c0 : i64
    %b46 = arith.andi %b43, %b45 : i1
    %b47 = arith.cmpi eq, %c, %cm1 : i64
    %b48 = arith.cmpi eq, %c, %lb_sp : i64
    %b49 = arith.cmpi eq, %c, %lb_gl : i64
    %b50 = arith.cmpi eq, %c, %lb_wj : i64
    %b51 = arith.cmpi eq, %c, %lb_cl : i64
    %b52 = arith.cmpi eq, %c, %lb_qu : i64
    %b53 = arith.cmpi eq, %c, %lb_cp : i64
    %b54 = arith.cmpi eq, %c, %lb_ex : i64
    %b55 = arith.cmpi eq, %c, %lb_is : i64
    %b56 = arith.cmpi eq, %c, %lb_sy : i64
    %b57 = arith.cmpi eq, %c, %lb_bk : i64
    %b58 = arith.cmpi eq, %c, %lb_cr : i64
    %b59 = arith.cmpi eq, %c, %lb_lf : i64
    %b60 = arith.cmpi eq, %c, %lb_nl : i64
    %b61 = arith.cmpi eq, %c, %lb_zw : i64
    %b62 = arith.ori %b48, %b49 : i1
    %b63 = arith.ori %b62, %b50 : i1
    %b64 = arith.ori %b63, %b51 : i1
    %b65 = arith.ori %b64, %b52 : i1
    %b66 = arith.ori %b65, %b53 : i1
    %b67 = arith.ori %b66, %b54 : i1
    %b68 = arith.ori %b67, %b55 : i1
    %b69 = arith.ori %b68, %b56 : i1
    %b70 = arith.ori %b69, %b57 : i1
    %b71 = arith.ori %b70, %b58 : i1
    %b72 = arith.ori %b71, %b59 : i1
    %b73 = arith.ori %b72, %b60 : i1
    %b74 = arith.ori %b73, %b61 : i1
    %b75 = arith.ori %b47, %b74 : i1
    %b76 = arith.andi %b46, %b75 : i1
    %b77 = arith.cmpi eq, %a, %lb_sp : i64
    %b78 = arith.cmpi eq, %b, %lb_is : i64
    %b79 = arith.cmpi eq, %c, %lb_nu : i64
    %b80 = arith.andi %b77, %b78 : i1
    %b81 = arith.andi %b80, %b79 : i1
    %b82 = arith.cmpi eq, %b, %lb_is : i64
    // LB16, LB17: (CL | CP) SP* x NS; B2 SP* x B2.  LB18: SP /.
    %b83 = arith.cmpi eq, %ln, %lb_cl : i64
    %b84 = arith.cmpi eq, %ln, %lb_cp : i64
    %b85 = arith.ori %b83, %b84 : i1
    %b86 = arith.cmpi eq, %b, %lb_ns : i64
    %b87 = arith.andi %b85, %b86 : i1
    %b88 = arith.cmpi eq, %ln, %lb_b2 : i64
    %b89 = arith.cmpi eq, %b, %lb_b2 : i64
    %b90 = arith.andi %b88, %b89 : i1
    %b91 = arith.cmpi eq, %a, %lb_sp : i64
    // LB19, LB19a: unresolved quotation marks.
    %b92 = arith.cmpi eq, %b, %lb_qu : i64
    %v93 = arith.andi %bf, %c2 : i64
    %b94 = arith.cmpi eq, %v93, %c0 : i64
    %b95 = arith.andi %b92, %b94 : i1
    %b96 = arith.cmpi eq, %a, %lb_qu : i64
    %v97 = arith.andi %af, %c4 : i64
    %b98 = arith.cmpi eq, %v97, %c0 : i64
    %b99 = arith.andi %b96, %b98 : i1
    %b100 = arith.cmpi eq, %b, %lb_qu : i64
    %v101 = arith.andi %af, %c1 : i64
    %b102 = arith.cmpi eq, %v101, %c0 : i64
    %b103 = arith.andi %b100, %b102 : i1
    %b104 = arith.cmpi eq, %c, %cm1 : i64
    %v105 = arith.andi %cf, %c1 : i64
    %b106 = arith.cmpi eq, %v105, %c0 : i64
    %b107 = arith.ori %b104, %b106 : i1
    %b108 = arith.cmpi eq, %b, %lb_qu : i64
    %b109 = arith.andi %b108, %b107 : i1
    %b110 = arith.cmpi eq, %a, %lb_qu : i64
    %v111 = arith.andi %bf, %c1 : i64
    %b112 = arith.cmpi eq, %v111, %c0 : i64
    %b113 = arith.andi %b110, %b112 : i1
    %b114 = arith.cmpi eq, %z, %cm1 : i64
    %v115 = arith.andi %zf, %c1 : i64
    %b116 = arith.cmpi eq, %v115, %c0 : i64
    %b117 = arith.ori %b114, %b116 : i1
    %b118 = arith.cmpi eq, %a, %lb_qu : i64
    %b119 = arith.andi %b118, %b117 : i1
    // LB20: / CB /.  LB20a: word-initial hyphen.
    %b120 = arith.cmpi eq, %a, %lb_cb : i64
    %b121 = arith.cmpi eq, %b, %lb_cb : i64
    %b122 = arith.ori %b120, %b121 : i1
    %b123 = arith.cmpi eq, %z, %cm1 : i64
    %b124 = arith.cmpi eq, %z, %lb_bk : i64
    %b125 = arith.cmpi eq, %z, %lb_cr : i64
    %b126 = arith.cmpi eq, %z, %lb_lf : i64
    %b127 = arith.cmpi eq, %z, %lb_nl : i64
    %b128 = arith.cmpi eq, %z, %lb_sp : i64
    %b129 = arith.cmpi eq, %z, %lb_zw : i64
    %b130 = arith.cmpi eq, %z, %lb_cb : i64
    %b131 = arith.cmpi eq, %z, %lb_gl : i64
    %b132 = arith.ori %b124, %b125 : i1
    %b133 = arith.ori %b132, %b126 : i1
    %b134 = arith.ori %b133, %b127 : i1
    %b135 = arith.ori %b134, %b128 : i1
    %b136 = arith.ori %b135, %b129 : i1
    %b137 = arith.ori %b136, %b130 : i1
    %b138 = arith.ori %b137, %b131 : i1
    %b139 = arith.ori %b123, %b138 : i1
    %b140 = arith.cmpi eq, %a, %lb_hy : i64
    %b141 = arith.cmpi eq, %a, %lb_hh : i64
    %b142 = arith.ori %b140, %b141 : i1
    %b143 = arith.cmpi eq, %b, %lb_al : i64
    %b144 = arith.cmpi eq, %b, %lb_hl : i64
    %b145 = arith.ori %b143, %b144 : i1
    %b146 = arith.andi %b139, %b142 : i1
    %b147 = arith.andi %b146, %b145 : i1
    // LB21-LB22.
    %b148 = arith.cmpi eq, %b, %lb_ba : i64
    %b149 = arith.cmpi eq, %b, %lb_hh : i64
    %b150 = arith.cmpi eq, %b, %lb_hy : i64
    %b151 = arith.cmpi eq, %b, %lb_ns : i64
    %b152 = arith.ori %b148, %b149 : i1
    %b153 = arith.ori %b152, %b150 : i1
    %b154 = arith.ori %b153, %b151 : i1
    %b155 = arith.cmpi eq, %a, %lb_bb : i64
    %b156 = arith.ori %b154, %b155 : i1
    %b157 = arith.cmpi eq, %z, %lb_hl : i64
    %b158 = arith.cmpi eq, %a, %lb_hy : i64
    %b159 = arith.cmpi eq, %a, %lb_hh : i64
    %b160 = arith.ori %b158, %b159 : i1
    %b161 = arith.cmpi eq, %b, %lb_hl : i64
    %b162 = arith.xori %b161, %true : i1
    %b163 = arith.andi %b157, %b160 : i1
    %b164 = arith.andi %b163, %b162 : i1
    %b165 = arith.cmpi eq, %a, %lb_sy : i64
    %b166 = arith.cmpi eq, %b, %lb_hl : i64
    %b167 = arith.andi %b165, %b166 : i1
    %b168 = arith.cmpi eq, %b, %lb_in : i64
    // LB23-LB25: numbers.
    %b169 = arith.cmpi eq, %a, %lb_al : i64
    %b170 = arith.cmpi eq, %a, %lb_hl : i64
    %b171 = arith.ori %b169, %b170 : i1
    %b172 = arith.cmpi eq, %b, %lb_nu : i64
    %b173 = arith.andi %b171, %b172 : i1
    %b174 = arith.cmpi eq, %a, %lb_nu : i64
    %b175 = arith.cmpi eq, %b, %lb_al : i64
    %b176 = arith.cmpi eq, %b, %lb_hl : i64
    %b177 = arith.ori %b175, %b176 : i1
    %b178 = arith.andi %b174, %b177 : i1
    %b179 = arith.ori %b173, %b178 : i1
    %b180 = arith.cmpi eq, %a, %lb_pr : i64
    %b181 = arith.cmpi eq, %b, %lb_id : i64
    %b182 = arith.cmpi eq, %b, %lb_eb : i64
    %b183 = arith.cmpi eq, %b, %lb_em : i64
    %b184 = arith.ori %b181, %b182 : i1
    %b185 = arith.ori %b184, %b183 : i1
    %b186 = arith.andi %b180, %b185 : i1
    %b187 = arith.cmpi eq, %a, %lb_id : i64
    %b188 = arith.cmpi eq, %a, %lb_eb : i64
    %b189 = arith.cmpi eq, %a, %lb_em : i64
    %b190 = arith.ori %b187, %b188 : i1
    %b191 = arith.ori %b190, %b189 : i1
    %b192 = arith.cmpi eq, %b, %lb_po : i64
    %b193 = arith.andi %b191, %b192 : i1
    %b194 = arith.ori %b186, %b193 : i1
    %b195 = arith.cmpi eq, %a, %lb_pr : i64
    %b196 = arith.cmpi eq, %a, %lb_po : i64
    %b197 = arith.ori %b195, %b196 : i1
    %b198 = arith.cmpi eq, %b, %lb_al : i64
    %b199 = arith.cmpi eq, %b, %lb_hl : i64
    %b200 = arith.ori %b198, %b199 : i1
    %b201 = arith.andi %b197, %b200 : i1
    %b202 = arith.cmpi eq, %a, %lb_al : i64
    %b203 = arith.cmpi eq, %a, %lb_hl : i64
    %b204 = arith.ori %b202, %b203 : i1
    %b205 = arith.cmpi eq, %b, %lb_pr : i64
    %b206 = arith.cmpi eq, %b, %lb_po : i64
    %b207 = arith.ori %b205, %b206 : i1
    %b208 = arith.andi %b204, %b207 : i1
    %b209 = arith.ori %b201, %b208 : i1
    %b210 = arith.cmpi eq, %num, %c2 : i64
    %b211 = arith.cmpi eq, %b, %lb_po : i64
    %b212 = arith.cmpi eq, %b, %lb_pr : i64
    %b213 = arith.ori %b211, %b212 : i1
    %b214 = arith.andi %b210, %b213 : i1
    %b215 = arith.cmpi eq, %num, %c1 : i64
    %b216 = arith.cmpi eq, %b, %lb_po : i64
    %b217 = arith.cmpi eq, %b, %lb_pr : i64
    %b218 = arith.cmpi eq, %b, %lb_nu : i64
    %b219 = arith.ori %b216, %b217 : i1
    %b220 = arith.ori %b219, %b218 : i1
    %b221 = arith.andi %b215, %b220 : i1
    %b222 = arith.cmpi eq, %c, %lb_nu : i64
    %b223 = arith.cmpi eq, %c, %lb_is : i64
    %b224 = arith.cmpi eq, %d, %lb_nu : i64
    %b225 = arith.andi %b223, %b224 : i1
    %b226 = arith.ori %b222, %b225 : i1
    %b227 = arith.cmpi eq, %a, %lb_po : i64
    %b228 = arith.cmpi eq, %a, %lb_pr : i64
    %b229 = arith.ori %b227, %b228 : i1
    %b230 = arith.cmpi eq, %b, %lb_op : i64
    %b231 = arith.andi %b229, %b230 : i1
    %b232 = arith.andi %b231, %b226 : i1
    %b233 = arith.cmpi eq, %a, %lb_po : i64
    %b234 = arith.cmpi eq, %a, %lb_pr : i64
    %b235 = arith.ori %b233, %b234 : i1
    %b236 = arith.cmpi eq, %b, %lb_nu : i64
    %b237 = arith.andi %b235, %b236 : i1
    %b238 = arith.cmpi eq, %a, %lb_hy : i64
    %b239 = arith.cmpi eq, %a, %lb_is : i64
    %b240 = arith.ori %b238, %b239 : i1
    %b241 = arith.cmpi eq, %b, %lb_nu : i64
    %b242 = arith.andi %b240, %b241 : i1
    // LB26, LB27: Korean syllable blocks.
    %b243 = arith.cmpi eq, %a, %lb_jl : i64
    %b244 = arith.cmpi eq, %b, %lb_jl : i64
    %b245 = arith.cmpi eq, %b, %lb_jv : i64
    %b246 = arith.cmpi eq, %b, %lb_h2 : i64
    %b247 = arith.cmpi eq, %b, %lb_h3 : i64
    %b248 = arith.ori %b244, %b245 : i1
    %b249 = arith.ori %b248, %b246 : i1
    %b250 = arith.ori %b249, %b247 : i1
    %b251 = arith.andi %b243, %b250 : i1
    %b252 = arith.cmpi eq, %a, %lb_jv : i64
    %b253 = arith.cmpi eq, %a, %lb_h2 : i64
    %b254 = arith.ori %b252, %b253 : i1
    %b255 = arith.cmpi eq, %b, %lb_jv : i64
    %b256 = arith.cmpi eq, %b, %lb_jt : i64
    %b257 = arith.ori %b255, %b256 : i1
    %b258 = arith.andi %b254, %b257 : i1
    %b259 = arith.cmpi eq, %a, %lb_jt : i64
    %b260 = arith.cmpi eq, %a, %lb_h3 : i64
    %b261 = arith.ori %b259, %b260 : i1
    %b262 = arith.cmpi eq, %b, %lb_jt : i64
    %b263 = arith.andi %b261, %b262 : i1
    %b264 = arith.cmpi eq, %a, %lb_jl : i64
    %b265 = arith.cmpi eq, %a, %lb_jv : i64
    %b266 = arith.cmpi eq, %a, %lb_jt : i64
    %b267 = arith.cmpi eq, %a, %lb_h2 : i64
    %b268 = arith.cmpi eq, %a, %lb_h3 : i64
    %b269 = arith.ori %b264, %b265 : i1
    %b270 = arith.ori %b269, %b266 : i1
    %b271 = arith.ori %b270, %b267 : i1
    %b272 = arith.ori %b271, %b268 : i1
    %b273 = arith.cmpi eq, %b, %lb_po : i64
    %b274 = arith.andi %b272, %b273 : i1
    %b275 = arith.cmpi eq, %a, %lb_pr : i64
    %b276 = arith.cmpi eq, %b, %lb_jl : i64
    %b277 = arith.cmpi eq, %b, %lb_jv : i64
    %b278 = arith.cmpi eq, %b, %lb_jt : i64
    %b279 = arith.cmpi eq, %b, %lb_h2 : i64
    %b280 = arith.cmpi eq, %b, %lb_h3 : i64
    %b281 = arith.ori %b276, %b277 : i1
    %b282 = arith.ori %b281, %b278 : i1
    %b283 = arith.ori %b282, %b279 : i1
    %b284 = arith.ori %b283, %b280 : i1
    %b285 = arith.andi %b275, %b284 : i1
    // LB28, LB28a: alphabetics; Brahmic orthographic syllables.
    %b286 = arith.cmpi eq, %a, %lb_al : i64
    %b287 = arith.cmpi eq, %a, %lb_hl : i64
    %b288 = arith.ori %b286, %b287 : i1
    %b289 = arith.cmpi eq, %b, %lb_al : i64
    %b290 = arith.cmpi eq, %b, %lb_hl : i64
    %b291 = arith.ori %b289, %b290 : i1
    %b292 = arith.andi %b288, %b291 : i1
    %b293 = arith.cmpi eq, %a, %lb_ap : i64
    %b294 = arith.cmpi eq, %b, %lb_ak : i64
    %b295 = arith.cmpi eq, %b, %lb_as : i64
    %b296 = arith.ori %b294, %b295 : i1
    %v297 = arith.andi %bf, %c8 : i64
    %b298 = arith.cmpi ne, %v297, %c0 : i64
    %b299 = arith.ori %b296, %b298 : i1
    %b300 = arith.andi %b293, %b299 : i1
    %b301 = arith.cmpi eq, %a, %lb_ak : i64
    %b302 = arith.cmpi eq, %a, %lb_as : i64
    %b303 = arith.ori %b301, %b302 : i1
    %v304 = arith.andi %af, %c8 : i64
    %b305 = arith.cmpi ne, %v304, %c0 : i64
    %b306 = arith.ori %b303, %b305 : i1
    %b307 = arith.cmpi eq, %b, %lb_vf : i64
    %b308 = arith.cmpi eq, %b, %lb_vi : i64
    %b309 = arith.ori %b307, %b308 : i1
    %b310 = arith.andi %b306, %b309 : i1
    %b311 = arith.cmpi eq, %z, %lb_ak : i64
    %b312 = arith.cmpi eq, %z, %lb_as : i64
    %b313 = arith.ori %b311, %b312 : i1
    %v314 = arith.andi %zf, %c8 : i64
    %b315 = arith.cmpi ne, %v314, %c0 : i64
    %b316 = arith.ori %b313, %b315 : i1
    %b317 = arith.cmpi eq, %a, %lb_vi : i64
    %b318 = arith.cmpi eq, %b, %lb_ak : i64
    %v319 = arith.andi %bf, %c8 : i64
    %b320 = arith.cmpi ne, %v319, %c0 : i64
    %b321 = arith.ori %b318, %b320 : i1
    %b322 = arith.andi %b316, %b317 : i1
    %b323 = arith.andi %b322, %b321 : i1
    %b324 = arith.cmpi eq, %a, %lb_ak : i64
    %b325 = arith.cmpi eq, %a, %lb_as : i64
    %b326 = arith.ori %b324, %b325 : i1
    %v327 = arith.andi %af, %c8 : i64
    %b328 = arith.cmpi ne, %v327, %c0 : i64
    %b329 = arith.ori %b326, %b328 : i1
    %b330 = arith.cmpi eq, %b, %lb_ak : i64
    %b331 = arith.cmpi eq, %b, %lb_as : i64
    %b332 = arith.ori %b330, %b331 : i1
    %v333 = arith.andi %bf, %c8 : i64
    %b334 = arith.cmpi ne, %v333, %c0 : i64
    %b335 = arith.ori %b332, %b334 : i1
    %b336 = arith.cmpi eq, %c, %lb_vf : i64
    %b337 = arith.andi %b329, %b335 : i1
    %b338 = arith.andi %b337, %b336 : i1
    // LB29, LB30: IS x letters; letters and non-East-Asian parentheses.
    %b339 = arith.cmpi eq, %a, %lb_is : i64
    %b340 = arith.cmpi eq, %b, %lb_al : i64
    %b341 = arith.cmpi eq, %b, %lb_hl : i64
    %b342 = arith.ori %b340, %b341 : i1
    %b343 = arith.andi %b339, %b342 : i1
    %b344 = arith.cmpi eq, %a, %lb_al : i64
    %b345 = arith.cmpi eq, %a, %lb_hl : i64
    %b346 = arith.cmpi eq, %a, %lb_nu : i64
    %b347 = arith.ori %b344, %b345 : i1
    %b348 = arith.ori %b347, %b346 : i1
    %b349 = arith.cmpi eq, %b, %lb_op : i64
    %v350 = arith.andi %bf, %c1 : i64
    %b351 = arith.cmpi eq, %v350, %c0 : i64
    %b352 = arith.andi %b348, %b349 : i1
    %b353 = arith.andi %b352, %b351 : i1
    %b354 = arith.cmpi eq, %a, %lb_cp : i64
    %v355 = arith.andi %af, %c1 : i64
    %b356 = arith.cmpi eq, %v355, %c0 : i64
    %b357 = arith.cmpi eq, %b, %lb_al : i64
    %b358 = arith.cmpi eq, %b, %lb_hl : i64
    %b359 = arith.cmpi eq, %b, %lb_nu : i64
    %b360 = arith.ori %b357, %b358 : i1
    %b361 = arith.ori %b360, %b359 : i1
    %b362 = arith.andi %b354, %b356 : i1
    %b363 = arith.andi %b362, %b361 : i1
    // LB30a: RI pairs.  LB30b: emoji modifiers.
    %b364 = arith.cmpi eq, %a, %lb_ri : i64
    %b365 = arith.cmpi eq, %b, %lb_ri : i64
    %b366 = arith.andi %b364, %b365 : i1
    %b367 = arith.andi %b366, %riodd : i1
    %b368 = arith.cmpi eq, %b, %lb_em : i64
    %b369 = arith.cmpi eq, %a, %lb_eb : i64
    %v370 = arith.andi %af, %c16 : i64
    %b371 = arith.cmpi ne, %v370, %c0 : i64
    %b372 = arith.ori %b369, %b371 : i1
    %b373 = arith.andi %b368, %b372 : i1
    // The first rule that applies decides; LB31 breaks otherwise.
    %s374 = arith.select %b373, %c0, %c1 : i64
    %s375 = arith.select %b367, %c0, %s374 : i64
    %s376 = arith.select %b363, %c0, %s375 : i64
    %s377 = arith.select %b353, %c0, %s376 : i64
    %s378 = arith.select %b343, %c0, %s377 : i64
    %s379 = arith.select %b338, %c0, %s378 : i64
    %s380 = arith.select %b323, %c0, %s379 : i64
    %s381 = arith.select %b310, %c0, %s380 : i64
    %s382 = arith.select %b300, %c0, %s381 : i64
    %s383 = arith.select %b292, %c0, %s382 : i64
    %s384 = arith.select %b285, %c0, %s383 : i64
    %s385 = arith.select %b274, %c0, %s384 : i64
    %s386 = arith.select %b263, %c0, %s385 : i64
    %s387 = arith.select %b258, %c0, %s386 : i64
    %s388 = arith.select %b251, %c0, %s387 : i64
    %s389 = arith.select %b242, %c0, %s388 : i64
    %s390 = arith.select %b237, %c0, %s389 : i64
    %s391 = arith.select %b232, %c0, %s390 : i64
    %s392 = arith.select %b221, %c0, %s391 : i64
    %s393 = arith.select %b214, %c0, %s392 : i64
    %s394 = arith.select %b209, %c0, %s393 : i64
    %s395 = arith.select %b194, %c0, %s394 : i64
    %s396 = arith.select %b179, %c0, %s395 : i64
    %s397 = arith.select %b168, %c0, %s396 : i64
    %s398 = arith.select %b167, %c0, %s397 : i64
    %s399 = arith.select %b164, %c0, %s398 : i64
    %s400 = arith.select %b156, %c0, %s399 : i64
    %s401 = arith.select %b147, %c0, %s400 : i64
    %s402 = arith.select %b122, %c1, %s401 : i64
    %s403 = arith.select %b119, %c0, %s402 : i64
    %s404 = arith.select %b113, %c0, %s403 : i64
    %s405 = arith.select %b109, %c0, %s404 : i64
    %s406 = arith.select %b103, %c0, %s405 : i64
    %s407 = arith.select %b99, %c0, %s406 : i64
    %s408 = arith.select %b95, %c0, %s407 : i64
    %s409 = arith.select %b91, %c1, %s408 : i64
    %s410 = arith.select %b90, %c0, %s409 : i64
    %s411 = arith.select %b87, %c0, %s410 : i64
    %s412 = arith.select %b82, %c0, %s411 : i64
    %s413 = arith.select %b81, %c1, %s412 : i64
    %s414 = arith.select %b76, %c0, %s413 : i64
    %s415 = arith.select %lnpi, %c0, %s414 : i64
    %s416 = arith.select %b42, %c0, %s415 : i64
    %s417 = arith.select %b41, %c0, %s416 : i64
    %s418 = arith.select %b34, %c0, %s417 : i64
    %s419 = arith.select %b26, %c0, %s418 : i64
    %s420 = arith.select %b25, %c0, %s419 : i64
    %s421 = arith.select %b22, %c0, %s420 : i64
    %s422 = arith.select %b20, %c1, %s421 : i64
    %s423 = arith.select %b19, %c0, %s422 : i64
    %s424 = arith.select %b16, %c0, %s423 : i64
    %s425 = arith.select %b9, %c2, %s424 : i64
    %s426 = arith.select %b4, %c0, %s425 : i64
    %s427 = arith.select %b1, %c2, %s426 : i64
    return %s427 : i64
  }


  // LB25 number state after an item of class x: 1 inside NU (SY | IS)*, 2
  // after such a run closed by CL or CP, 0 otherwise.
  func.func private @lb_num(%x: i64, %prev: i64) -> i64 {
    %lb_nu = layout.constant @UCD_LB_NU
    %c1 = arith.constant 1 : i64
    %lb_sy = layout.constant @UCD_LB_SY
    %lb_is = layout.constant @UCD_LB_IS
    %lb_cl = layout.constant @UCD_LB_CL
    %lb_cp = layout.constant @UCD_LB_CP
    %c2 = arith.constant 2 : i64
    %c0 = arith.constant 0 : i64
    %b1 = arith.cmpi eq, %x, %lb_nu : i64
    %b2 = arith.cmpi eq, %prev, %c1 : i64
    %b3 = arith.cmpi eq, %x, %lb_sy : i64
    %b4 = arith.cmpi eq, %x, %lb_is : i64
    %b5 = arith.ori %b3, %b4 : i1
    %b6 = arith.andi %b5, %b2 : i1
    %b7 = arith.cmpi eq, %x, %lb_cl : i64
    %b8 = arith.cmpi eq, %x, %lb_cp : i64
    %b9 = arith.ori %b7, %b8 : i1
    %b10 = arith.andi %b9, %b2 : i1
    %s11 = arith.select %b10, %c2, %c0 : i64
    %b12 = arith.ori %b1, %b6 : i1
    %s13 = arith.select %b12, %c1, %s11 : i64
    return %s13 : i64
  }

  // LB15a applies after an item of class x with flags xf preceded by z (-1
  // at the start of the text): (sot | BK | CR | LF | NL | OP | QU | GL | SP |
  // ZW) [\p{Pi}&QU].
  func.func private @lb_piok(%x: i64, %xf: i64, %z: i64) -> i1 {
    %lb_qu = layout.constant @UCD_LB_QU
    %c2 = arith.constant 2 : i64
    %c0 = arith.constant 0 : i64
    %cm1 = arith.constant -1 : i64
    %lb_bk = layout.constant @UCD_LB_BK
    %lb_cr = layout.constant @UCD_LB_CR
    %lb_lf = layout.constant @UCD_LB_LF
    %lb_nl = layout.constant @UCD_LB_NL
    %lb_op = layout.constant @UCD_LB_OP
    %lb_gl = layout.constant @UCD_LB_GL
    %lb_sp = layout.constant @UCD_LB_SP
    %lb_zw = layout.constant @UCD_LB_ZW
    %b1 = arith.cmpi eq, %x, %lb_qu : i64
    %v2 = arith.andi %xf, %c2 : i64
    %b3 = arith.cmpi ne, %v2, %c0 : i64
    %b4 = arith.andi %b1, %b3 : i1
    %b5 = arith.cmpi eq, %z, %cm1 : i64
    %b6 = arith.cmpi eq, %z, %lb_bk : i64
    %b7 = arith.cmpi eq, %z, %lb_cr : i64
    %b8 = arith.cmpi eq, %z, %lb_lf : i64
    %b9 = arith.cmpi eq, %z, %lb_nl : i64
    %b10 = arith.cmpi eq, %z, %lb_op : i64
    %b11 = arith.cmpi eq, %z, %lb_qu : i64
    %b12 = arith.cmpi eq, %z, %lb_gl : i64
    %b13 = arith.cmpi eq, %z, %lb_sp : i64
    %b14 = arith.cmpi eq, %z, %lb_zw : i64
    %b15 = arith.ori %b6, %b7 : i1
    %b16 = arith.ori %b15, %b8 : i1
    %b17 = arith.ori %b16, %b9 : i1
    %b18 = arith.ori %b17, %b10 : i1
    %b19 = arith.ori %b18, %b11 : i1
    %b20 = arith.ori %b19, %b12 : i1
    %b21 = arith.ori %b20, %b13 : i1
    %b22 = arith.ori %b21, %b14 : i1
    %b23 = arith.ori %b5, %b22 : i1
    %b24 = arith.andi %b4, %b23 : i1
    return %b24 : i1
  }

  func.func @lb_breaks(%buf: !llvm.ptr, %len: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %cm1 = arith.constant -1 : i64
    %lb_sp = layout.constant @UCD_LB_SP
    %lb_ri = layout.constant @UCD_LB_RI
    %true = arith.constant true
    %n1 = arith.addi %len, %c1 : i64
    %zero8 = arith.constant 0 : i8
    "llvm.intr.memset"(%out, %zero8, %n1) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
    %two8 = arith.constant 2 : i8
    %endp = llvm.getelementptr %out[%len] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %empty = arith.cmpi sle, %len, %c0 : i64
    scf.if %empty {
    } else {
      // The window: A (classes a, af), Z before it, B starting at bs, C, D.
      %ia4:3 = func.call @lb_item(%buf, %len, %c0) : (!llvm.ptr, i64, i64) -> (i64, i64, i64)
      %ib8:3 = func.call @lb_item(%buf, %len, %ia4#0) : (!llvm.ptr, i64, i64) -> (i64, i64, i64)
      %ic12:3 = func.call @lb_item(%buf, %len, %ib8#0) : (!llvm.ptr, i64, i64) -> (i64, i64, i64)
      %id16:3 = func.call @lb_item(%buf, %len, %ic12#0) : (!llvm.ptr, i64, i64) -> (i64, i64, i64)
      %b17 = arith.cmpi eq, %ia4#1, %lb_sp : i64
      %s18 = arith.select %b17, %cm1, %ia4#1 : i64
      %pi19 = func.call @lb_piok(%ia4#1, %ia4#2, %cm1) : (i64, i64, i64) -> i1
      %num20 = func.call @lb_num(%ia4#1, %c0) : (i64, i64) -> i64
      %b21 = arith.cmpi eq, %ia4#1, %lb_ri : i64
      %w:18 = scf.while (%bs = %ia4#0, %b = %ib8#1, %bf = %ib8#2, %be = %ib8#0, %c = %ic12#1, %cf = %ic12#2, %ce = %ic12#0, %d = %id16#1, %df = %id16#2, %de = %id16#0, %a = %ia4#1, %af = %ia4#2, %z = %cm1, %zf = %c0, %ln = %s18, %lnpi = %pi19, %num = %num20, %riodd = %b21) : (i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i1, i64, i1) -> (i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i1, i64, i1) {
        %b22 = arith.cmpi ne, %b, %cm1 : i64
        scf.condition(%b22) %bs, %b, %bf, %be, %c, %cf, %ce, %d, %df, %de, %a, %af, %z, %zf, %ln, %lnpi, %num, %riodd : i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i1, i64, i1
      } do {
      ^bb0(%bs0: i64, %b0: i64, %bf0: i64, %be0: i64, %c0_: i64, %cf0: i64, %ce0: i64, %d0: i64, %df0: i64, %de0: i64, %a0: i64, %af0: i64, %z0: i64, %zf0: i64, %ln0: i64, %lnpi0: i1, %num0: i64, %riodd0: i1):
        %v23 = func.call @lb_rule(%a0, %af0, %z0, %zf0, %b0, %bf0, %c0_, %cf0, %d0, %ln0, %lnpi0, %num0, %riodd0) : (i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i1, i64, i1) -> i64
        %v8 = arith.trunci %v23 : i64 to i8
        %op = llvm.getelementptr %out[%bs0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.store %v8, %op : i8, !llvm.ptr
        // Slide: B becomes A, C becomes B, D becomes C; decode the new D.
        %nd27:3 = func.call @lb_item(%buf, %len, %de0) : (!llvm.ptr, i64, i64) -> (i64, i64, i64)
        %b28 = arith.cmpi eq, %b0, %lb_sp : i64
        %pi29 = func.call @lb_piok(%b0, %bf0, %a0) : (i64, i64, i64) -> i1
        %s30 = arith.select %b28, %ln0, %b0 : i64
        %s31 = arith.select %b28, %lnpi0, %pi29 : i1
        %num32 = func.call @lb_num(%b0, %num0) : (i64, i64) -> i64
        %b33 = arith.cmpi eq, %b0, %lb_ri : i64
        %b34 = arith.xori %riodd0, %true : i1
        %b35 = arith.andi %b33, %b34 : i1
        scf.yield %be0, %c0_, %cf0, %ce0, %d0, %df0, %de0, %nd27#1, %nd27#2, %nd27#0, %b0, %bf0, %a0, %af0, %s30, %s31, %num32, %b35 : i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i1, i64, i1
      }
    }
    llvm.store %two8, %endp : i8, !llvm.ptr
    return %c0 : i64
  }
}
