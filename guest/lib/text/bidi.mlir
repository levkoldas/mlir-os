// Unicode Bidirectional Algorithm (UAX #9, revision 52 for Unicode
// 18.0.0), complete for one paragraph: P2-P3 (paragraph level, isolates
// skipped), X1-X8 with the directional status stack of BD8 (max_depth 125,
// overflow isolate and embedding counters, valid isolate count), X9
// (removal of embedding/override initiators, PDF and BN), X10 (isolating
// run sequences across matching isolate initiators and PDIs, BD9, BD13;
// sos and eos), W1-W7, N0 (bracket pairs by BD16 with its 63-entry stack and
// canonically equivalent brackets via ucd_bracket_id, NSM after a changed
// bracket), N1-N2, I1-I2, and per line L1 and L2.  Mirroring (L4) is left
// to shaping: ucd_mirror on characters at odd levels.
//
// The working types, the matching PDI of each isolate initiator (and the
// initiator of each matched PDI), the current isolating run sequence and
// its bracket pairs live in one scratch allocation of 14 bytes per
// character; each isolating run sequence is gathered as an index list and
// resolved in place.  The official BidiCharacterTest passes in full on the
// host build; the test image runs the subset tools/ucd_fetch.sh keeps
// (guest/test/lib/text/bidi_test.mlir).
//
// API:
//   bidi_levels(cps, n, dir, levels) -> paragraph level 0 | 1, or -EINVAL
//       (dir not -1, 0, 1 or n < 0), -ENOMEM
//       cps: n code points (i32) of one paragraph (a B only at the end);
//       dir 0 LTR, 1 RTL, -1 auto (P2-P3, LTR when no strong character).
//       levels (i8 per character): the resolved embedding levels after
//       I1-I2; X9-removed characters get the level of the character before
//       them (the paragraph level at the start), as in the reference
//       implementation's BidiCharacterTest convention.
//   bidi_line(cps, levels, para, start, end, map) -> 0
//       L1 on levels[start, end) (original classes from cps; para is
//       bidi_levels' result), then L2: map[v] (i32, v < end - start) is the
//       logical index (start + k) shown at visual position v.
//
// Complexity: bidi_levels O(n) for X1-X10, W1-W7, N1-I2, plus O(n) per
// FSI for its P2-P3 scan and, for N0, O(length) per bracket pair to find
// the strong types inside and before it; O(n) scratch, O(1) stack.
// bidi_line O(m * d) for m characters on the line and d levels to reverse
// (at most 126).
module {
  func.func private @ucd_props(i64) -> i64
  func.func private @ucd_bracket_id(i64) -> i64
  func.func private @alloc(i64) -> !llvm.ptr
  func.func private @free(!llvm.ptr)

  func.func private @bd_ld8(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v = llvm.load %q : !llvm.ptr -> i8
    %r = arith.extsi %v : i8 to i64
    return %r : i64
  }

  func.func private @bd_st8(%p: !llvm.ptr, %i: i64, %v: i64) {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %t = arith.trunci %v : i64 to i8
    llvm.store %t, %q : i8, !llvm.ptr
    return
  }

  func.func private @bd_ld32(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %v = llvm.load %q : !llvm.ptr -> i32
    %r = arith.extsi %v : i32 to i64
    return %r : i64
  }

  func.func private @bd_st32(%p: !llvm.ptr, %i: i64, %v: i64) {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %t = arith.trunci %v : i64 to i32
    llvm.store %t, %q : i32, !llvm.ptr
    return
  }

  // Working type of the k-th character of the isolating run sequence.
  func.func private @bd_tget(%t: !llvm.ptr, %seq: !llvm.ptr, %k: i64) -> i64 {
    %x1 = func.call @bd_ld32(%seq, %k) : (!llvm.ptr, i64) -> i64
    %x2 = func.call @bd_ld8(%t, %x1) : (!llvm.ptr, i64) -> i64
    return %x2 : i64
  }

  func.func private @bd_tset(%t: !llvm.ptr, %seq: !llvm.ptr, %k: i64, %v: i64) {
    %x1 = func.call @bd_ld32(%seq, %k) : (!llvm.ptr, i64) -> i64
    func.call @bd_st8(%t, %x1, %v) : (!llvm.ptr, i64, i64) -> ()
    return
  }

  // Bidi_Class of a code point.
  func.func private @bd_class(%cp: i64) -> i64 {
    %bc_shift = layout.constant @UCD_BC_SHIFT
    %bc_mask = layout.constant @UCD_BC_MASK
    %rec1 = func.call @ucd_props(%cp) : (i64) -> i64
    %v2 = arith.shrui %rec1, %bc_shift : i64
    %v3 = arith.andi %v2, %bc_mask : i64
    return %v3 : i64
  }

  // X9: embedding and override initiators, PDF and BN are removed.
  func.func private @bd_removed(%x: i64) -> i1 {
    %bc_bn = layout.constant @UCD_BC_BN
    %bc_lre = layout.constant @UCD_BC_LRE
    %bc_pdf = layout.constant @UCD_BC_PDF
    %b1 = arith.cmpi eq, %x, %bc_bn : i64
    %b2 = arith.cmpi sge, %x, %bc_lre : i64
    %b3 = arith.cmpi sle, %x, %bc_pdf : i64
    %b4 = arith.andi %b2, %b3 : i1
    %b5 = arith.ori %b1, %b4 : i1
    return %b5 : i1
  }

  // LRI, RLI or FSI.
  func.func private @bd_isoinit(%x: i64) -> i1 {
    %bc_lri = layout.constant @UCD_BC_LRI
    %bc_fsi = layout.constant @UCD_BC_FSI
    %b1 = arith.cmpi sge, %x, %bc_lri : i64
    %b2 = arith.cmpi sle, %x, %bc_fsi : i64
    %b3 = arith.andi %b1, %b2 : i1
    return %b3 : i1
  }

  // Neutral or isolate formatting character (B, S, WS, ON, LRI, RLI, FSI, PDI).
  func.func private @bd_ni(%x: i64) -> i1 {
    %bc_b = layout.constant @UCD_BC_B
    %bc_on = layout.constant @UCD_BC_ON
    %bc_lri = layout.constant @UCD_BC_LRI
    %bc_pdi = layout.constant @UCD_BC_PDI
    %b1 = arith.cmpi sge, %x, %bc_b : i64
    %b2 = arith.cmpi sle, %x, %bc_on : i64
    %b3 = arith.andi %b1, %b2 : i1
    %b4 = arith.cmpi sge, %x, %bc_lri : i64
    %b5 = arith.cmpi sle, %x, %bc_pdi : i64
    %b6 = arith.andi %b4, %b5 : i1
    %b7 = arith.ori %b3, %b6 : i1
    return %b7 : i1
  }

  // Strong direction of a resolved type for N0-N1: L for L, R for R, EN, AN
  // (and AL); -1 otherwise.
  func.func private @bd_sdir(%x: i64) -> i64 {
    %bc_l = layout.constant @UCD_BC_L
    %bc_r = layout.constant @UCD_BC_R
    %bc_al = layout.constant @UCD_BC_AL
    %bc_en = layout.constant @UCD_BC_EN
    %bc_an = layout.constant @UCD_BC_AN
    %cm1 = arith.constant -1 : i64
    %b1 = arith.cmpi eq, %x, %bc_l : i64
    %b2 = arith.cmpi eq, %x, %bc_r : i64
    %b3 = arith.cmpi eq, %x, %bc_al : i64
    %b4 = arith.cmpi eq, %x, %bc_en : i64
    %b5 = arith.cmpi eq, %x, %bc_an : i64
    %b6 = arith.ori %b2, %b3 : i1
    %b7 = arith.ori %b6, %b4 : i1
    %b8 = arith.ori %b7, %b5 : i1
    %s9 = arith.select %b8, %bc_r, %cm1 : i64
    %s10 = arith.select %b1, %bc_l, %s9 : i64
    return %s10 : i64
  }

  // P2, P3: the direction of the first L, R or AL in [s, e), skipping
  // characters between an isolate initiator and its matching PDI (to the end
  // when it has none): 0, 1, or -1 when there is none.
  func.func private @bd_first_strong(%orig: !llvm.ptr, %mpdi: !llvm.ptr, %s: i64, %e: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c0 = arith.constant 0 : i64
    %cm1 = arith.constant -1 : i64
    %cm2 = arith.constant -2 : i64
    %bc_l = layout.constant @UCD_BC_L
    %bc_r = layout.constant @UCD_BC_R
    %bc_al = layout.constant @UCD_BC_AL
    %w1:2 = scf.while (%i = %s, %r = %cm2) : (i64, i64) -> (i64, i64) {
      %b2 = arith.cmpi slt, %i, %e : i64
      %b3 = arith.cmpi eq, %r, %cm2 : i64
      %b4 = arith.andi %b2, %b3 : i1
      scf.condition(%b4) %i, %r : i64, i64
    } do {
    ^bb0(%i_: i64, %r_: i64):
      %x5 = func.call @bd_ld8(%orig, %i_) : (!llvm.ptr, i64) -> i64
      %b6 = arith.cmpi eq, %x5, %bc_l : i64
      %b7 = arith.cmpi eq, %x5, %bc_r : i64
      %b8 = arith.cmpi eq, %x5, %bc_al : i64
      %b9 = arith.ori %b7, %b8 : i1
      %iso10 = func.call @bd_isoinit(%x5) : (i64) -> i1
      %x11 = func.call @bd_ld32(%mpdi, %i_) : (!llvm.ptr, i64) -> i64
      %b12 = arith.cmpi sge, %x11, %c0 : i64
      %s13 = arith.select %b12, %x11, %e : i64
      %s14 = arith.select %iso10, %s13, %i_ : i64
      %v15 = arith.addi %s14, %c1 : i64
      %s16 = arith.select %b9, %c1, %cm2 : i64
      %s17 = arith.select %b6, %c0, %s16 : i64
      scf.yield %v15, %s17 : i64, i64
    }
    %b18 = arith.cmpi eq, %w1#1, %cm2 : i64
    %s19 = arith.select %b18, %cm1, %w1#1 : i64
    return %s19 : i64
  }

  // X1-X8: explicit embedding levels into lev (BD8 directional status
  // stack of max_depth 125 + 2 entries: level | override << 8 | isolate << 16,
  // override 1 = L, 2 = R), overridden types into t.  X9-removed characters get
  // the level of the embedding they occur in (replaced at the end).
  func.func private @bd_explicit(%orig: !llvm.ptr, %t: !llvm.ptr, %mpdi: !llvm.ptr, %lev: !llvm.ptr, %n: i64, %para: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c125 = arith.constant 125 : i64
    %c255 = arith.constant 255 : i64
    %c3 = arith.constant 3 : i64
    %bc_lre = layout.constant @UCD_BC_LRE
    %bc_rlo = layout.constant @UCD_BC_RLO
    %bc_fsi = layout.constant @UCD_BC_FSI
    %false = arith.constant false
    %bc_rle = layout.constant @UCD_BC_RLE
    %bc_rli = layout.constant @UCD_BC_RLI
    %cm2 = arith.constant -2 : i64
    %bc_lro = layout.constant @UCD_BC_LRO
    %bc_r = layout.constant @UCD_BC_R
    %bc_l = layout.constant @UCD_BC_L
    %bc_pdi = layout.constant @UCD_BC_PDI
    %bc_pdf = layout.constant @UCD_BC_PDF
    %bc_b = layout.constant @UCD_BC_B
    %c65536 = arith.constant 65536 : i64
    %true = arith.constant true
    %bc_bn = layout.constant @UCD_BC_BN
    %c128 = arith.constant 128 : i64
    %stack = llvm.alloca %c128 x i64 : (i64) -> !llvm.ptr
    llvm.store %para, %stack : i64, !llvm.ptr
    %f2:4 = scf.for %k1 = %c0 to %n step %c1 iter_args(%a3 = %c1, %a4 = %c0, %a5 = %c0, %a6 = %c0) -> (i64, i64, i64, i64) : i64 {
      %v7 = arith.subi %a3, %c1 : i64
      %tpk1 = llvm.getelementptr %stack[%v7] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %top8 = llvm.load %tpk1 : !llvm.ptr -> i64
      %v9 = arith.andi %top8, %c255 : i64
      %v10 = arith.shrui %top8, %c8 : i64
      %v11 = arith.andi %v10, %c3 : i64
      %v12 = arith.shrui %top8, %c16 : i64
      %b13 = arith.cmpi ne, %v12, %c0 : i64
      %x14 = func.call @bd_ld8(%orig, %k1) : (!llvm.ptr, i64) -> i64
      %b15 = arith.cmpi sge, %x14, %bc_lre : i64
      %b16 = arith.cmpi sle, %x14, %bc_rlo : i64
      %b17 = arith.andi %b15, %b16 : i1
      %iso18 = func.call @bd_isoinit(%x14) : (i64) -> i1
      // Direction of a new embedding or isolate (FSI by P2-P3 on its
      // content), its level, validity (X5a-X5c, X2-X5).
      %b19 = arith.cmpi eq, %x14, %bc_fsi : i64
      %i20 = scf.if %b19 -> (i1) {
        %x21 = func.call @bd_ld32(%mpdi, %k1) : (!llvm.ptr, i64) -> i64
        %b22 = arith.cmpi sge, %x21, %c0 : i64
        %s23 = arith.select %b22, %x21, %n : i64
        %v24 = arith.addi %k1, %c1 : i64
        %fs25 = func.call @bd_first_strong(%orig, %mpdi, %v24, %s23) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
        %b26 = arith.cmpi eq, %fs25, %c1 : i64
        scf.yield %b26 : i1
      } else {
        scf.yield %false : i1
      }
      %b27 = arith.cmpi eq, %x14, %bc_rle : i64
      %b28 = arith.cmpi eq, %x14, %bc_rlo : i64
      %b29 = arith.cmpi eq, %x14, %bc_rli : i64
      %b30 = arith.ori %b27, %b28 : i1
      %b31 = arith.ori %b30, %b29 : i1
      %b32 = arith.ori %b31, %i20 : i1
      %v33 = arith.addi %v9, %c1 : i64
      %v34 = arith.ori %v33, %c1 : i64
      %v35 = arith.addi %v9, %c2 : i64
      %v36 = arith.andi %v35, %cm2 : i64
      %s37 = arith.select %b32, %v34, %v36 : i64
      %b38 = arith.cmpi sle, %s37, %c125 : i64
      %b39 = arith.cmpi eq, %a4, %c0 : i64
      %b40 = arith.cmpi eq, %a5, %c0 : i64
      %b41 = arith.andi %b38, %b39 : i1
      %b42 = arith.andi %b41, %b40 : i1
      %b43 = arith.cmpi eq, %x14, %bc_rlo : i64
      %b44 = arith.cmpi eq, %x14, %bc_lro : i64
      %s45 = arith.select %b44, %c1, %c0 : i64
      %s46 = arith.select %b43, %c2, %s45 : i64
      %b47 = arith.cmpi eq, %v11, %c2 : i64
      %s48 = arith.select %b47, %bc_r, %bc_l : i64
      %b49 = arith.cmpi ne, %v11, %c0 : i64
      %b50 = arith.cmpi eq, %x14, %bc_pdi : i64
      %b51 = arith.cmpi eq, %x14, %bc_pdf : i64
      %b52 = arith.cmpi eq, %x14, %bc_b : i64
      %i53:4 = scf.if %b17 -> (i64, i64, i64, i64) {
        // X2-X5: embeddings and overrides.
        func.call @bd_st8(%lev, %k1, %v9) : (!llvm.ptr, i64, i64) -> ()
        %i54:4 = scf.if %b42 -> (i64, i64, i64, i64) {
          %v55 = arith.shli %s46, %c8 : i64
          %ent56 = arith.ori %s37, %v55 : i64
          %ppent56 = llvm.getelementptr %stack[%a3] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          llvm.store %ent56, %ppent56 : i64, !llvm.ptr
          %v57 = arith.addi %a3, %c1 : i64
          scf.yield %v57, %a4, %a5, %a6 : i64, i64, i64, i64
        } else {
          %b58 = arith.cmpi eq, %a4, %c0 : i64
          %v59 = arith.addi %a5, %c1 : i64
          %s60 = arith.select %b58, %v59, %a5 : i64
          scf.yield %a3, %a4, %s60, %a6 : i64, i64, i64, i64
        }
        scf.yield %i54#0, %i54#1, %i54#2, %i54#3 : i64, i64, i64, i64
      } else {
        %i61:4 = scf.if %iso18 -> (i64, i64, i64, i64) {
          // X5a-X5c: isolate initiators.
          func.call @bd_st8(%lev, %k1, %v9) : (!llvm.ptr, i64, i64) -> ()
          scf.if %b49 {
            func.call @bd_st8(%t, %k1, %s48) : (!llvm.ptr, i64, i64) -> ()
          }
          %i62:4 = scf.if %b42 -> (i64, i64, i64, i64) {
            %ent63 = arith.ori %s37, %c65536 : i64
            %ppent63 = llvm.getelementptr %stack[%a3] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            llvm.store %ent63, %ppent63 : i64, !llvm.ptr
            %v64 = arith.addi %a3, %c1 : i64
            %v65 = arith.addi %a6, %c1 : i64
            scf.yield %v64, %a4, %a5, %v65 : i64, i64, i64, i64
          } else {
            %v66 = arith.addi %a4, %c1 : i64
            scf.yield %a3, %v66, %a5, %a6 : i64, i64, i64, i64
          }
          scf.yield %i62#0, %i62#1, %i62#2, %i62#3 : i64, i64, i64, i64
        } else {
          %i67:4 = scf.if %b50 -> (i64, i64, i64, i64) {
            // X6a: PDI closes the innermost valid isolate.
            %b68 = arith.cmpi sgt, %a4, %c0 : i64
            %i69:4 = scf.if %b68 -> (i64, i64, i64, i64) {
              %v70 = arith.subi %a4, %c1 : i64
              scf.yield %a3, %v70, %a5, %a6 : i64, i64, i64, i64
            } else {
              %b71 = arith.cmpi eq, %a6, %c0 : i64
              %i72:4 = scf.if %b71 -> (i64, i64, i64, i64) {
                scf.yield %a3, %a4, %a5, %a6 : i64, i64, i64, i64
              } else {
                // Pop to and including the topmost isolate entry.
                %w73:1 = scf.while (%jk1 = %a3) : (i64) -> (i64) {
                  %v74 = arith.subi %jk1, %c1 : i64
                  %pe75 = llvm.getelementptr %stack[%v74] : (!llvm.ptr, i64) -> !llvm.ptr, i64
                  %ev76 = llvm.load %pe75 : !llvm.ptr -> i64
                  %v77 = arith.shrui %ev76, %c16 : i64
                  %b78 = arith.cmpi eq, %v77, %c0 : i64
                  scf.condition(%b78) %jk1 : i64
                } do {
                ^bb0(%jk1_: i64):
                  %v79 = arith.subi %jk1_, %c1 : i64
                  scf.yield %v79 : i64
                }
                %v80 = arith.subi %w73#0, %c1 : i64
                %v81 = arith.subi %a6, %c1 : i64
                scf.yield %v80, %a4, %c0, %v81 : i64, i64, i64, i64
              }
              scf.yield %i72#0, %i72#1, %i72#2, %i72#3 : i64, i64, i64, i64
            }
            %v82 = arith.subi %i69#0, %c1 : i64
            %pe83 = llvm.getelementptr %stack[%v82] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            %nt84 = llvm.load %pe83 : !llvm.ptr -> i64
            %v85 = arith.andi %nt84, %c255 : i64
            %v86 = arith.shrui %nt84, %c8 : i64
            %v87 = arith.andi %v86, %c3 : i64
            func.call @bd_st8(%lev, %k1, %v85) : (!llvm.ptr, i64, i64) -> ()
            %b88 = arith.cmpi ne, %v87, %c0 : i64
            scf.if %b88 {
              %b89 = arith.cmpi eq, %v87, %c2 : i64
              %s90 = arith.select %b89, %bc_r, %bc_l : i64
              func.call @bd_st8(%t, %k1, %s90) : (!llvm.ptr, i64, i64) -> ()
            }
            scf.yield %i69#0, %i69#1, %i69#2, %i69#3 : i64, i64, i64, i64
          } else {
            %i91:4 = scf.if %b51 -> (i64, i64, i64, i64) {
              // X7: PDF.
              func.call @bd_st8(%lev, %k1, %v9) : (!llvm.ptr, i64, i64) -> ()
              %b92 = arith.cmpi sgt, %a4, %c0 : i64
              %b93 = arith.cmpi sgt, %a5, %c0 : i64
              %b94 = arith.xori %b13, %true : i1
              %b95 = arith.cmpi sge, %a3, %c2 : i64
              %b96 = arith.andi %b94, %b95 : i1
              %b97 = arith.xori %b92, %true : i1
              %b98 = arith.andi %b97, %b93 : i1
              %v99 = arith.subi %a5, %c1 : i64
              %s100 = arith.select %b98, %v99, %a5 : i64
              %b101 = arith.xori %b92, %true : i1
              %b102 = arith.xori %b93, %true : i1
              %b103 = arith.andi %b101, %b102 : i1
              %b104 = arith.andi %b103, %b96 : i1
              %v105 = arith.subi %a3, %c1 : i64
              %s106 = arith.select %b104, %v105, %a3 : i64
              scf.yield %s106, %a4, %s100, %a6 : i64, i64, i64, i64
            } else {
              // X8 (B gets the paragraph level), X6 (everything else).
              %s107 = arith.select %b52, %para, %v9 : i64
              func.call @bd_st8(%lev, %k1, %s107) : (!llvm.ptr, i64, i64) -> ()
              %b108 = arith.xori %b52, %true : i1
              %b109 = arith.cmpi eq, %x14, %bc_bn : i64
              %b110 = arith.xori %b109, %true : i1
              %b111 = arith.andi %b49, %b108 : i1
              %b112 = arith.andi %b111, %b110 : i1
              scf.if %b112 {
                func.call @bd_st8(%t, %k1, %s48) : (!llvm.ptr, i64, i64) -> ()
              }
              scf.yield %a3, %a4, %a5, %a6 : i64, i64, i64, i64
            }
            scf.yield %i91#0, %i91#1, %i91#2, %i91#3 : i64, i64, i64, i64
          }
          scf.yield %i67#0, %i67#1, %i67#2, %i67#3 : i64, i64, i64, i64
        }
        scf.yield %i61#0, %i61#1, %i61#2, %i61#3 : i64, i64, i64, i64
      }
      scf.yield %i53#0, %i53#1, %i53#2, %i53#3 : i64, i64, i64, i64
    }
    return
  }

  // W1-W7, N0-N2 over the isolating run sequence seq[0..m) (indices into
  // the paragraph) at embedding level `level`, with sos and eos (L or R);
  // resolved types go to t.  pair is scratch for N0 (m entries).
  func.func private @bd_resolve(%cps: !llvm.ptr, %orig: !llvm.ptr, %t: !llvm.ptr, %seq: !llvm.ptr, %pair: !llvm.ptr, %m: i64, %level: i64, %sos: i64, %eos: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c32 = arith.constant 32 : i64
    %c63 = arith.constant 63 : i64
    %c4294967295 = arith.constant 4294967295 : i64
    %bc_l = layout.constant @UCD_BC_L
    %bc_r = layout.constant @UCD_BC_R
    %bc_nsm = layout.constant @UCD_BC_NSM
    %bc_pdi = layout.constant @UCD_BC_PDI
    %bc_on = layout.constant @UCD_BC_ON
    %bc_al = layout.constant @UCD_BC_AL
    %bc_en = layout.constant @UCD_BC_EN
    %bc_an = layout.constant @UCD_BC_AN
    %bc_es = layout.constant @UCD_BC_ES
    %bc_cs = layout.constant @UCD_BC_CS
    %cm1 = arith.constant -1 : i64
    %bc_et = layout.constant @UCD_BC_ET
    %false = arith.constant false
    %true = arith.constant true
    %bpt_shift = layout.constant @UCD_BPT_SHIFT
    %bpt_mask = layout.constant @UCD_BPT_MASK
    %bpt_o = layout.constant @UCD_BPT_o
    %bpt_c = layout.constant @UCD_BPT_c
    %c64 = arith.constant 64 : i64
    %bstack = llvm.alloca %c64 x i64 : (i64) -> !llvm.ptr
    %v1 = arith.andi %level, %c1 : i64
    %b2 = arith.cmpi ne, %v1, %c0 : i64
    %s3 = arith.select %b2, %bc_r, %bc_l : i64
    // W1: NSM takes the type of the previous character (ON after an
    // isolate initiator or PDI, sos at the start).
    %f5:1 = scf.for %k4 = %c0 to %m step %c1 iter_args(%a6 = %sos) -> (i64) : i64 {
      %T7 = func.call @bd_tget(%t, %seq, %k4) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %b8 = arith.cmpi eq, %T7, %bc_nsm : i64
      %iso9 = func.call @bd_isoinit(%a6) : (i64) -> i1
      %b10 = arith.cmpi eq, %a6, %bc_pdi : i64
      %b11 = arith.ori %iso9, %b10 : i1
      %s12 = arith.select %b11, %bc_on, %a6 : i64
      %s13 = arith.select %b8, %s12, %T7 : i64
      func.call @bd_tset(%t, %seq, %k4, %s13) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
      scf.yield %s13 : i64
    }
    // W2: EN after AL (last strong type, sos at the start) becomes AN.
    // W3: AL becomes R.
    %f15:1 = scf.for %k14 = %c0 to %m step %c1 iter_args(%a16 = %sos) -> (i64) : i64 {
      %T17 = func.call @bd_tget(%t, %seq, %k14) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %b18 = arith.cmpi eq, %T17, %bc_l : i64
      %b19 = arith.cmpi eq, %T17, %bc_r : i64
      %b20 = arith.cmpi eq, %T17, %bc_al : i64
      %b21 = arith.ori %b18, %b19 : i1
      %b22 = arith.ori %b21, %b20 : i1
      %b23 = arith.cmpi eq, %T17, %bc_en : i64
      %b24 = arith.cmpi eq, %a16, %bc_al : i64
      %b25 = arith.andi %b23, %b24 : i1
      %s26 = arith.select %b25, %bc_an, %T17 : i64
      %b27 = arith.cmpi eq, %s26, %bc_al : i64
      %s28 = arith.select %b27, %bc_r, %s26 : i64
      func.call @bd_tset(%t, %seq, %k14, %s28) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
      %s29 = arith.select %b22, %T17, %a16 : i64
      scf.yield %s29 : i64
    }
    // W4: a single ES between EN, a single CS between two of EN or AN.
    %v30 = arith.subi %m, %c1 : i64
    scf.for %k31 = %c1 to %v30 step %c1 : i64 {
      %v32 = arith.subi %k31, %c1 : i64
      %v33 = arith.addi %k31, %c1 : i64
      %T34 = func.call @bd_tget(%t, %seq, %v32) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %T35 = func.call @bd_tget(%t, %seq, %k31) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %T36 = func.call @bd_tget(%t, %seq, %v33) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %b37 = arith.cmpi eq, %T35, %bc_es : i64
      %b38 = arith.cmpi eq, %T34, %bc_en : i64
      %b39 = arith.cmpi eq, %T36, %bc_en : i64
      %b40 = arith.andi %b37, %b38 : i1
      %b41 = arith.andi %b40, %b39 : i1
      %b42 = arith.cmpi eq, %T35, %bc_cs : i64
      %b43 = arith.cmpi eq, %T34, %T36 : i64
      %b44 = arith.cmpi eq, %T34, %bc_en : i64
      %b45 = arith.cmpi eq, %T34, %bc_an : i64
      %b46 = arith.ori %b44, %b45 : i1
      %b47 = arith.andi %b42, %b43 : i1
      %b48 = arith.andi %b47, %b46 : i1
      %b49 = arith.ori %b41, %b48 : i1
      %s50 = arith.select %b49, %T34, %T35 : i64
      func.call @bd_tset(%t, %seq, %k31, %s50) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
    }
    // W5: ET adjacent to EN becomes EN (forward pass for ET runs after EN,
    // backward pass for runs before EN).
    %f52:1 = scf.for %k51 = %c0 to %m step %c1 iter_args(%a53 = %cm1) -> (i64) : i64 {
      %T54 = func.call @bd_tget(%t, %seq, %k51) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %b55 = arith.cmpi eq, %T54, %bc_et : i64
      %b56 = arith.cmpi eq, %a53, %bc_en : i64
      %b57 = arith.andi %b55, %b56 : i1
      %s58 = arith.select %b57, %bc_en, %T54 : i64
      func.call @bd_tset(%t, %seq, %k51, %s58) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
      scf.yield %s58 : i64
    }
    %f60:1 = scf.for %k59 = %c0 to %m step %c1 iter_args(%a61 = %cm1) -> (i64) : i64 {
      %v62 = arith.subi %v30, %k59 : i64
      %T63 = func.call @bd_tget(%t, %seq, %v62) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %b64 = arith.cmpi eq, %T63, %bc_et : i64
      %b65 = arith.cmpi eq, %a61, %bc_en : i64
      %b66 = arith.andi %b64, %b65 : i1
      %s67 = arith.select %b66, %bc_en, %T63 : i64
      func.call @bd_tset(%t, %seq, %v62, %s67) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
      scf.yield %s67 : i64
    }
    // W6: remaining ES, ET, CS become ON.  W7: EN after L (or sos L)
    // becomes L.
    %f69:1 = scf.for %k68 = %c0 to %m step %c1 iter_args(%a70 = %sos) -> (i64) : i64 {
      %T71 = func.call @bd_tget(%t, %seq, %k68) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %b72 = arith.cmpi eq, %T71, %bc_es : i64
      %b73 = arith.cmpi eq, %T71, %bc_et : i64
      %b74 = arith.cmpi eq, %T71, %bc_cs : i64
      %b75 = arith.ori %b72, %b73 : i1
      %b76 = arith.ori %b75, %b74 : i1
      %s77 = arith.select %b76, %bc_on, %T71 : i64
      %b78 = arith.cmpi eq, %s77, %bc_l : i64
      %b79 = arith.cmpi eq, %s77, %bc_r : i64
      %b80 = arith.ori %b78, %b79 : i1
      %b81 = arith.cmpi eq, %s77, %bc_en : i64
      %b82 = arith.cmpi eq, %a70, %bc_l : i64
      %b83 = arith.andi %b81, %b82 : i1
      %s84 = arith.select %b83, %bc_l, %s77 : i64
      func.call @bd_tset(%t, %seq, %k68, %s84) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
      %s85 = arith.select %b80, %s77, %a70 : i64
      scf.yield %s85 : i64
    }
    // N0, BD16: bracket pairs among characters of type ON, a stack of 63
    // openings (entry: id << 32 | k); a full stack stops the search.
    scf.for %k86 = %c0 to %m step %c1 : i64 {
      func.call @bd_st32(%pair, %k86, %cm1) : (!llvm.ptr, i64, i64) -> ()
    }
    %w87:3 = scf.while (%bk = %c0, %bsp = %c0, %bstop = %false) : (i64, i64, i1) -> (i64, i64, i1) {
      %b88 = arith.cmpi slt, %bk, %m : i64
      %b89 = arith.xori %bstop, %true : i1
      %b90 = arith.andi %b88, %b89 : i1
      scf.condition(%b90) %bk, %bsp, %bstop : i64, i64, i1
    } do {
    ^bb0(%bk_: i64, %bsp_: i64, %bstop_: i1):
      %T91 = func.call @bd_tget(%t, %seq, %bk_) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %b92 = arith.cmpi eq, %T91, %bc_on : i64
      %i93:2 = scf.if %b92 -> (i64, i1) {
        %x94 = func.call @bd_ld32(%seq, %bk_) : (!llvm.ptr, i64) -> i64
        %x95 = func.call @bd_ld32(%cps, %x94) : (!llvm.ptr, i64) -> i64
        %rec96 = func.call @ucd_props(%x95) : (i64) -> i64
        %v97 = arith.shrui %rec96, %bpt_shift : i64
        %v98 = arith.andi %v97, %bpt_mask : i64
        %b99 = arith.cmpi eq, %v98, %bpt_o : i64
        %b100 = arith.cmpi eq, %v98, %bpt_c : i64
        %i101:2 = scf.if %b99 -> (i64, i1) {
          %b102 = arith.cmpi sge, %bsp_, %c63 : i64
          %i103:2 = scf.if %b102 -> (i64, i1) {
            scf.yield %bsp_, %true : i64, i1
          } else {
            %id104 = func.call @ucd_bracket_id(%x95) : (i64) -> i64
            %v105 = arith.shli %id104, %c32 : i64
            %v106 = arith.ori %v105, %bk_ : i64
            %pe107 = llvm.getelementptr %bstack[%bsp_] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            llvm.store %v106, %pe107 : i64, !llvm.ptr
            %v108 = arith.addi %bsp_, %c1 : i64
            scf.yield %v108, %false : i64, i1
          }
          scf.yield %i103#0, %i103#1 : i64, i1
        } else {
          %i109:2 = scf.if %b100 -> (i64, i1) {
            %id110 = func.call @ucd_bracket_id(%x95) : (i64) -> i64
            // Search the stack from the top for the same pair id.
            %w111:2 = scf.while (%jbk_ = %bsp_, %hbk_ = %cm1) : (i64, i64) -> (i64, i64) {
              %b112 = arith.cmpi sgt, %jbk_, %c0 : i64
              %b113 = arith.cmpi slt, %hbk_, %c0 : i64
              %b114 = arith.andi %b112, %b113 : i1
              scf.condition(%b114) %jbk_, %hbk_ : i64, i64
            } do {
            ^bb0(%jbk__: i64, %hbk__: i64):
              %v115 = arith.subi %jbk__, %c1 : i64
              %pe116 = llvm.getelementptr %bstack[%v115] : (!llvm.ptr, i64) -> !llvm.ptr, i64
              %e117 = llvm.load %pe116 : !llvm.ptr -> i64
              %v118 = arith.shrui %e117, %c32 : i64
              %b119 = arith.cmpi eq, %v118, %id110 : i64
              %s120 = arith.select %b119, %v115, %hbk__ : i64
              scf.yield %v115, %s120 : i64, i64
            }
            %b121 = arith.cmpi sge, %w111#1, %c0 : i64
            %i122 = scf.if %b121 -> (i64) {
              %pe123 = llvm.getelementptr %bstack[%w111#1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
              %e124 = llvm.load %pe123 : !llvm.ptr -> i64
              %v125 = arith.andi %e124, %c4294967295 : i64
              func.call @bd_st32(%pair, %v125, %bk_) : (!llvm.ptr, i64, i64) -> ()
              scf.yield %w111#1 : i64
            } else {
              scf.yield %bsp_ : i64
            }
            scf.yield %i122, %false : i64, i1
          } else {
            scf.yield %bsp_, %false : i64, i1
          }
          scf.yield %i109#0, %i109#1 : i64, i1
        }
        scf.yield %i101#0, %i101#1 : i64, i1
      } else {
        scf.yield %bsp_, %false : i64, i1
      }
      %v126 = arith.addi %bk_, %c1 : i64
      scf.yield %v126, %i93#0, %i93#1 : i64, i64, i1
    }
    // N0 for each pair in order of the opening bracket: a strong type
    // inside matching the embedding direction e wins; else an opposite one
    // with the same context before the opening bracket (sos at the start);
    // else e.  NSMs (by original type) after a changed bracket follow it.
    scf.for %k127 = %c0 to %m step %c1 : i64 {
      %x128 = func.call @bd_ld32(%pair, %k127) : (!llvm.ptr, i64) -> i64
      %b129 = arith.cmpi sge, %x128, %c0 : i64
      scf.if %b129 {
        %v130 = arith.addi %k127, %c1 : i64
        %w131:2 = scf.while (%njk127 = %v130, %nfk127 = %cm1) : (i64, i64) -> (i64, i64) {
          %b132 = arith.cmpi slt, %njk127, %x128 : i64
          %b133 = arith.cmpi ne, %nfk127, %s3 : i64
          %b134 = arith.andi %b132, %b133 : i1
          scf.condition(%b134) %njk127, %nfk127 : i64, i64
        } do {
        ^bb0(%njk127_: i64, %nfk127_: i64):
          %T135 = func.call @bd_tget(%t, %seq, %njk127_) : (!llvm.ptr, !llvm.ptr, i64) -> i64
          %sd136 = func.call @bd_sdir(%T135) : (i64) -> i64
          %b137 = arith.cmpi sge, %sd136, %c0 : i64
          %s138 = arith.select %b137, %sd136, %nfk127_ : i64
          %v139 = arith.addi %njk127_, %c1 : i64
          scf.yield %v139, %s138 : i64, i64
        }
        %b140 = arith.cmpi sge, %w131#1, %c0 : i64
        scf.if %b140 {
          %b141 = arith.cmpi ne, %w131#1, %s3 : i64
          %i142 = scf.if %b141 -> (i64) {
            %v143 = arith.subi %k127, %c1 : i64
            %w144:2 = scf.while (%cjk127 = %v143, %cdk127 = %cm1) : (i64, i64) -> (i64, i64) {
              %b145 = arith.cmpi sge, %cjk127, %c0 : i64
              %b146 = arith.cmpi slt, %cdk127, %c0 : i64
              %b147 = arith.andi %b145, %b146 : i1
              scf.condition(%b147) %cjk127, %cdk127 : i64, i64
            } do {
            ^bb0(%cjk127_: i64, %cdk127_: i64):
              %T148 = func.call @bd_tget(%t, %seq, %cjk127_) : (!llvm.ptr, !llvm.ptr, i64) -> i64
              %sd149 = func.call @bd_sdir(%T148) : (i64) -> i64
              %v150 = arith.subi %cjk127_, %c1 : i64
              scf.yield %v150, %sd149 : i64, i64
            }
            %b151 = arith.cmpi sge, %w144#1, %c0 : i64
            %s152 = arith.select %b151, %w144#1, %sos : i64
            %b153 = arith.cmpi eq, %s152, %w131#1 : i64
            %s154 = arith.select %b153, %w131#1, %s3 : i64
            scf.yield %s154 : i64
          } else {
            scf.yield %w131#1 : i64
          }
          func.call @bd_tset(%t, %seq, %k127, %i142) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
          %v155 = arith.addi %k127, %c1 : i64
          %w156:1 = scf.while (%sjk127 = %v155) : (i64) -> (i64) {
            %b157 = arith.cmpi slt, %sjk127, %m : i64
            %i158 = scf.if %b157 -> (i1) {
              %x159 = func.call @bd_ld32(%seq, %sjk127) : (!llvm.ptr, i64) -> i64
              %x160 = func.call @bd_ld8(%orig, %x159) : (!llvm.ptr, i64) -> i64
              %b161 = arith.cmpi eq, %x160, %bc_nsm : i64
              scf.yield %b161 : i1
            } else {
              scf.yield %false : i1
            }
            scf.condition(%i158) %sjk127 : i64
          } do {
          ^bb0(%sjk127_: i64):
            func.call @bd_tset(%t, %seq, %sjk127_, %i142) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
            %v162 = arith.addi %sjk127_, %c1 : i64
            scf.yield %v162 : i64
          }
          func.call @bd_tset(%t, %seq, %x128, %i142) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
          %v163 = arith.addi %x128, %c1 : i64
          %w164:1 = scf.while (%sjx128 = %v163) : (i64) -> (i64) {
            %b165 = arith.cmpi slt, %sjx128, %m : i64
            %i166 = scf.if %b165 -> (i1) {
              %x167 = func.call @bd_ld32(%seq, %sjx128) : (!llvm.ptr, i64) -> i64
              %x168 = func.call @bd_ld8(%orig, %x167) : (!llvm.ptr, i64) -> i64
              %b169 = arith.cmpi eq, %x168, %bc_nsm : i64
              scf.yield %b169 : i1
            } else {
              scf.yield %false : i1
            }
            scf.condition(%i166) %sjx128 : i64
          } do {
          ^bb0(%sjx128_: i64):
            func.call @bd_tset(%t, %seq, %sjx128_, %i142) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
            %v170 = arith.addi %sjx128_, %c1 : i64
            scf.yield %v170 : i64
          }
        }
      }
    }
    // N1, N2: a run of NIs between the same strong direction (EN and AN
    // count as R; sos/eos at the ends) takes it, otherwise e.
    %w171:1 = scf.while (%nk = %c0) : (i64) -> (i64) {
      %b172 = arith.cmpi slt, %nk, %m : i64
      scf.condition(%b172) %nk : i64
    } do {
    ^bb0(%nk_: i64):
      %T173 = func.call @bd_tget(%t, %seq, %nk_) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %ni174 = func.call @bd_ni(%T173) : (i64) -> i1
      %i175 = scf.if %ni174 -> (i64) {
        %w176:1 = scf.while (%ejnk_ = %nk_) : (i64) -> (i64) {
          %b177 = arith.cmpi slt, %ejnk_, %m : i64
          %i178 = scf.if %b177 -> (i1) {
            %T179 = func.call @bd_tget(%t, %seq, %ejnk_) : (!llvm.ptr, !llvm.ptr, i64) -> i64
            %ni180 = func.call @bd_ni(%T179) : (i64) -> i1
            scf.yield %ni180 : i1
          } else {
            scf.yield %false : i1
          }
          scf.condition(%i178) %ejnk_ : i64
        } do {
        ^bb0(%ejnk__: i64):
          %v181 = arith.addi %ejnk__, %c1 : i64
          scf.yield %v181 : i64
        }
        %b182 = arith.cmpi eq, %nk_, %c0 : i64
        %i183 = scf.if %b182 -> (i64) {
          scf.yield %sos : i64
        } else {
          %v184 = arith.subi %nk_, %c1 : i64
          %T185 = func.call @bd_tget(%t, %seq, %v184) : (!llvm.ptr, !llvm.ptr, i64) -> i64
          %sd186 = func.call @bd_sdir(%T185) : (i64) -> i64
          scf.yield %sd186 : i64
        }
        %b187 = arith.cmpi eq, %w176#0, %m : i64
        %i188 = scf.if %b187 -> (i64) {
          scf.yield %eos : i64
        } else {
          %T189 = func.call @bd_tget(%t, %seq, %w176#0) : (!llvm.ptr, !llvm.ptr, i64) -> i64
          %sd190 = func.call @bd_sdir(%T189) : (i64) -> i64
          scf.yield %sd190 : i64
        }
        %b191 = arith.cmpi eq, %i183, %i188 : i64
        %s192 = arith.select %b191, %i183, %s3 : i64
        scf.for %k193 = %nk_ to %w176#0 step %c1 : i64 {
          func.call @bd_tset(%t, %seq, %k193, %s192) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
        }
        scf.yield %w176#0 : i64
      } else {
        %v194 = arith.addi %nk_, %c1 : i64
        scf.yield %v194 : i64
      }
      scf.yield %i175 : i64
    }
    return
  }

  func.func @bidi_levels(%cps: !llvm.ptr, %n: i64, %dir: i64, %lev: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %cm1 = arith.constant -1 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c10 = arith.constant 10 : i64
    %cm12 = arith.constant -12 : i64
    %cm22 = arith.constant -22 : i64
    %bc_l = layout.constant @UCD_BC_L
    %bc_r = layout.constant @UCD_BC_R
    %c14 = arith.constant 14 : i64
    %bc_pdi = layout.constant @UCD_BC_PDI
    %true = arith.constant true
    %false = arith.constant false
    %bc_an = layout.constant @UCD_BC_AN
    %bc_en = layout.constant @UCD_BC_EN
    %dlo = arith.cmpi slt, %dir, %cm1 : i64
    %dhi = arith.cmpi sgt, %dir, %c1 : i64
    %nneg = arith.cmpi slt, %n, %c0 : i64
    %bad0 = arith.ori %dlo, %dhi : i1
    %bad = arith.ori %bad0, %nneg : i1
    %empty = arith.cmpi eq, %n, %c0 : i64
    %dir1 = arith.cmpi eq, %dir, %c1 : i64
    %epara = arith.select %dir1, %c1, %c0 : i64
    %i1 = scf.if %bad -> (i64) {
      scf.yield %cm22 : i64
    } else {
      %i2 = scf.if %empty -> (i64) {
        scf.yield %epara : i64
      } else {
        // Scratch: mpdi, seq, pair (i32), orig, t (i8): 14 bytes per character.
        %v3 = arith.muli %n, %c14 : i64
        %mem4 = func.call @alloc(%v3) : (i64) -> !llvm.ptr
        %null = llvm.mlir.zero : !llvm.ptr
        %oom5 = llvm.icmp "eq" %mem4, %null : !llvm.ptr
        %i6 = scf.if %oom5 -> (i64) {
          scf.yield %cm12 : i64
        } else {
          %mpdi = llvm.getelementptr %mem4[0] : (!llvm.ptr) -> !llvm.ptr, i32
          %seq = llvm.getelementptr %mpdi[%n] : (!llvm.ptr, i64) -> !llvm.ptr, i32
          %pair = llvm.getelementptr %seq[%n] : (!llvm.ptr, i64) -> !llvm.ptr, i32
          %orig = llvm.getelementptr %pair[%n] : (!llvm.ptr, i64) -> !llvm.ptr, i32
          %t = llvm.getelementptr %orig[%n] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          // Original classes; BD9 matching PDIs (seq as the initiator stack).
          scf.for %k7 = %c0 to %n step %c1 : i64 {
            %x8 = func.call @bd_ld32(%cps, %k7) : (!llvm.ptr, i64) -> i64
            %bc9 = func.call @bd_class(%x8) : (i64) -> i64
            func.call @bd_st8(%orig, %k7, %bc9) : (!llvm.ptr, i64, i64) -> ()
            func.call @bd_st8(%t, %k7, %bc9) : (!llvm.ptr, i64, i64) -> ()
            func.call @bd_st32(%mpdi, %k7, %cm1) : (!llvm.ptr, i64, i64) -> ()
          }
          %f11:1 = scf.for %k10 = %c0 to %n step %c1 iter_args(%a12 = %c0) -> (i64) : i64 {
            %x13 = func.call @bd_ld8(%orig, %k10) : (!llvm.ptr, i64) -> i64
            %iso14 = func.call @bd_isoinit(%x13) : (i64) -> i1
            %i15 = scf.if %iso14 -> (i64) {
              func.call @bd_st32(%seq, %a12, %k10) : (!llvm.ptr, i64, i64) -> ()
              %v16 = arith.addi %a12, %c1 : i64
              scf.yield %v16 : i64
            } else {
              %b17 = arith.cmpi eq, %x13, %bc_pdi : i64
              %b18 = arith.cmpi sgt, %a12, %c0 : i64
              %b19 = arith.andi %b17, %b18 : i1
              %i20 = scf.if %b19 -> (i64) {
                %v21 = arith.subi %a12, %c1 : i64
                %x22 = func.call @bd_ld32(%seq, %v21) : (!llvm.ptr, i64) -> i64
                func.call @bd_st32(%mpdi, %x22, %k10) : (!llvm.ptr, i64, i64) -> ()
                func.call @bd_st32(%mpdi, %k10, %x22) : (!llvm.ptr, i64, i64) -> ()
                scf.yield %v21 : i64
              } else {
                scf.yield %a12 : i64
              }
              scf.yield %i20 : i64
            }
            scf.yield %i15 : i64
          }
          // P2, P3: paragraph level.
          %fs23 = func.call @bd_first_strong(%orig, %mpdi, %c0, %n) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
          %b24 = arith.cmpi eq, %dir, %cm1 : i64
          %b25 = arith.cmpi eq, %fs23, %c1 : i64
          %s26 = arith.select %b25, %c1, %c0 : i64
          %s27 = arith.select %b24, %s26, %dir : i64
          func.call @bd_explicit(%orig, %t, %mpdi, %lev, %n, %s27) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> ()
          // X10: isolating run sequences.  A level run starts at a kept
          // character whose level differs from the previous kept one; it
          // starts a new sequence unless it is a matched PDI (whose run
          // continues the sequence of its initiator).
          %f29:1 = scf.for %k28 = %c0 to %n step %c1 iter_args(%a30 = %cm1) -> (i64) : i64 {
            %x31 = func.call @bd_ld8(%orig, %k28) : (!llvm.ptr, i64) -> i64
            %rm32 = func.call @bd_removed(%x31) : (i64) -> i1
            %i33 = scf.if %rm32 -> (i64) {
              scf.yield %a30 : i64
            } else {
              %x34 = func.call @bd_ld8(%lev, %k28) : (!llvm.ptr, i64) -> i64
              %b35 = arith.cmpi ne, %x34, %a30 : i64
              %x36 = func.call @bd_ld32(%mpdi, %k28) : (!llvm.ptr, i64) -> i64
              %b37 = arith.cmpi eq, %x31, %bc_pdi : i64
              %b38 = arith.cmpi sge, %x36, %c0 : i64
              %b39 = arith.andi %b37, %b38 : i1
              %b40 = arith.xori %b39, %true : i1
              %b41 = arith.andi %b35, %b40 : i1
              scf.if %b41 {
                // Collect the sequence: follow kept characters of the
                // same level, jump from a run-ending initiator to its
                // matching PDI.
                %w42:3 = scf.while (%sjk28 = %k28, %smk28 = %c0, %sek28 = %k28) : (i64, i64, i64) -> (i64, i64, i64) {
                  %b43 = arith.cmpi sge, %sjk28, %c0 : i64
                  scf.condition(%b43) %sjk28, %smk28, %sek28 : i64, i64, i64
                } do {
                ^bb0(%sjk28_: i64, %smk28_: i64, %sek28_: i64):
                  func.call @bd_st32(%seq, %smk28_, %sjk28_) : (!llvm.ptr, i64, i64) -> ()
                  %x44 = func.call @bd_ld8(%lev, %sjk28_) : (!llvm.ptr, i64) -> i64
                  %v45 = arith.addi %sjk28_, %c1 : i64
                  %w46:1 = scf.while (%qsjk28_ = %v45) : (i64) -> (i64) {
                    %b47 = arith.cmpi slt, %qsjk28_, %n : i64
                    %i48 = scf.if %b47 -> (i1) {
                      %x49 = func.call @bd_ld8(%orig, %qsjk28_) : (!llvm.ptr, i64) -> i64
                      %rm50 = func.call @bd_removed(%x49) : (i64) -> i1
                      scf.yield %rm50 : i1
                    } else {
                      scf.yield %false : i1
                    }
                    scf.condition(%i48) %qsjk28_ : i64
                  } do {
                  ^bb0(%qsjk28__: i64):
                    %v51 = arith.addi %qsjk28__, %c1 : i64
                    scf.yield %v51 : i64
                  }
                  %b52 = arith.cmpi slt, %w46#0, %n : i64
                  %i53 = scf.if %b52 -> (i1) {
                    %x54 = func.call @bd_ld8(%lev, %w46#0) : (!llvm.ptr, i64) -> i64
                    %b55 = arith.cmpi eq, %x54, %x44 : i64
                    scf.yield %b55 : i1
                  } else {
                    scf.yield %false : i1
                  }
                  %x56 = func.call @bd_ld8(%orig, %sjk28_) : (!llvm.ptr, i64) -> i64
                  %x57 = func.call @bd_ld32(%mpdi, %sjk28_) : (!llvm.ptr, i64) -> i64
                  %iso58 = func.call @bd_isoinit(%x56) : (i64) -> i1
                  %b59 = arith.cmpi sge, %x57, %c0 : i64
                  %b60 = arith.andi %iso58, %b59 : i1
                  %s61 = arith.select %b60, %x57, %cm1 : i64
                  %s62 = arith.select %i53, %w46#0, %s61 : i64
                  %v63 = arith.addi %smk28_, %c1 : i64
                  scf.yield %s62, %v63, %sjk28_ : i64, i64, i64
                }
                // sos: the level of the kept character before the
                // sequence (the paragraph level at the start); eos: of
                // the one after it, the paragraph level at the end or
                // after an isolate initiator.
                %v64 = arith.subi %k28, %c1 : i64
                %w65:1 = scf.while (%pqk28 = %v64) : (i64) -> (i64) {
                  %b66 = arith.cmpi sge, %pqk28, %c0 : i64
                  %i67 = scf.if %b66 -> (i1) {
                    %x68 = func.call @bd_ld8(%orig, %pqk28) : (!llvm.ptr, i64) -> i64
                    %rm69 = func.call @bd_removed(%x68) : (i64) -> i1
                    scf.yield %rm69 : i1
                  } else {
                    scf.yield %false : i1
                  }
                  scf.condition(%i67) %pqk28 : i64
                } do {
                ^bb0(%pqk28_: i64):
                  %v70 = arith.subi %pqk28_, %c1 : i64
                  scf.yield %v70 : i64
                }
                %b71 = arith.cmpi sge, %w65#0, %c0 : i64
                %i72 = scf.if %b71 -> (i64) {
                  %x73 = func.call @bd_ld8(%lev, %w65#0) : (!llvm.ptr, i64) -> i64
                  scf.yield %x73 : i64
                } else {
                  scf.yield %s27 : i64
                }
                %v74 = arith.addi %w42#2, %c1 : i64
                %w75:1 = scf.while (%nqk28 = %v74) : (i64) -> (i64) {
                  %b76 = arith.cmpi slt, %nqk28, %n : i64
                  %i77 = scf.if %b76 -> (i1) {
                    %x78 = func.call @bd_ld8(%orig, %nqk28) : (!llvm.ptr, i64) -> i64
                    %rm79 = func.call @bd_removed(%x78) : (i64) -> i1
                    scf.yield %rm79 : i1
                  } else {
                    scf.yield %false : i1
                  }
                  scf.condition(%i77) %nqk28 : i64
                } do {
                ^bb0(%nqk28_: i64):
                  %v80 = arith.addi %nqk28_, %c1 : i64
                  scf.yield %v80 : i64
                }
                %x81 = func.call @bd_ld8(%orig, %w42#2) : (!llvm.ptr, i64) -> i64
                %iso82 = func.call @bd_isoinit(%x81) : (i64) -> i1
                %b83 = arith.cmpi slt, %w75#0, %n : i64
                %b84 = arith.xori %iso82, %true : i1
                %b85 = arith.andi %b83, %b84 : i1
                %i86 = scf.if %b85 -> (i64) {
                  %x87 = func.call @bd_ld8(%lev, %w75#0) : (!llvm.ptr, i64) -> i64
                  scf.yield %x87 : i64
                } else {
                  scf.yield %s27 : i64
                }
                %x88 = func.call @bd_ld8(%lev, %k28) : (!llvm.ptr, i64) -> i64
                %b89 = arith.cmpi sgt, %i72, %x88 : i64
                %s90 = arith.select %b89, %i72, %x88 : i64
                %v91 = arith.andi %s90, %c1 : i64
                %b92 = arith.cmpi ne, %v91, %c0 : i64
                %s93 = arith.select %b92, %bc_r, %bc_l : i64
                %b94 = arith.cmpi sgt, %i86, %x88 : i64
                %s95 = arith.select %b94, %i86, %x88 : i64
                %v96 = arith.andi %s95, %c1 : i64
                %b97 = arith.cmpi ne, %v96, %c0 : i64
                %s98 = arith.select %b97, %bc_r, %bc_l : i64
                func.call @bd_resolve(%cps, %orig, %t, %seq, %pair, %w42#1, %x88, %s93, %s98) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> ()
              }
              scf.yield %x34 : i64
            }
            scf.yield %i33 : i64
          }
          // I1, I2 on the kept characters; X9-removed ones take the level of
          // the character before them (the paragraph level at the start).
          %f100:1 = scf.for %k99 = %c0 to %n step %c1 iter_args(%a101 = %s27) -> (i64) : i64 {
            %x102 = func.call @bd_ld8(%orig, %k99) : (!llvm.ptr, i64) -> i64
            %rm103 = func.call @bd_removed(%x102) : (i64) -> i1
            %i104 = scf.if %rm103 -> (i64) {
              scf.yield %a101 : i64
            } else {
              %x105 = func.call @bd_ld8(%lev, %k99) : (!llvm.ptr, i64) -> i64
              %x106 = func.call @bd_ld8(%t, %k99) : (!llvm.ptr, i64) -> i64
              %v107 = arith.andi %x105, %c1 : i64
              %b108 = arith.cmpi ne, %v107, %c0 : i64
              %b109 = arith.cmpi eq, %x106, %bc_r : i64
              %b110 = arith.cmpi eq, %x106, %bc_an : i64
              %b111 = arith.cmpi eq, %x106, %bc_en : i64
              %b112 = arith.ori %b110, %b111 : i1
              %v113 = arith.addi %x105, %c1 : i64
              %v114 = arith.addi %x105, %c2 : i64
              %s115 = arith.select %b112, %v114, %x105 : i64
              %s116 = arith.select %b109, %v113, %s115 : i64
              %b117 = arith.cmpi eq, %x106, %bc_l : i64
              %b118 = arith.cmpi eq, %x106, %bc_en : i64
              %b119 = arith.cmpi eq, %x106, %bc_an : i64
              %b120 = arith.ori %b117, %b118 : i1
              %b121 = arith.ori %b120, %b119 : i1
              %v122 = arith.addi %x105, %c1 : i64
              %s123 = arith.select %b121, %v122, %x105 : i64
              %s124 = arith.select %b108, %s123, %s116 : i64
              scf.yield %s124 : i64
            }
            func.call @bd_st8(%lev, %k99, %i104) : (!llvm.ptr, i64, i64) -> ()
            scf.yield %i104 : i64
          }
          func.call @free(%mem4) : (!llvm.ptr) -> ()
          scf.yield %s27 : i64
        }
        scf.yield %i6 : i64
      }
      scf.yield %i2 : i64
    }
    return %i1 : i64
  }

  func.func @bidi_line(%cps: !llvm.ptr, %lev: !llvm.ptr, %para: i64, %start: i64, %end: i64, %map: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c127 = arith.constant 127 : i64
    %true = arith.constant true
    %bc_s = layout.constant @UCD_BC_S
    %bc_b = layout.constant @UCD_BC_B
    %bc_ws = layout.constant @UCD_BC_WS
    %bc_fsi = layout.constant @UCD_BC_FSI
    %bc_lri = layout.constant @UCD_BC_LRI
    %bc_rli = layout.constant @UCD_BC_RLI
    %bc_pdi = layout.constant @UCD_BC_PDI
    %false = arith.constant false
    // L1: S and B, and whitespace, isolate formatting and X9-removed
    // characters before them or at the end of the line, get the paragraph
    // level (original classes).
    %v1 = arith.subi %end, %start : i64
    %f3:1 = scf.for %k2 = %c0 to %v1 step %c1 iter_args(%a4 = %true) -> (i1) : i64 {
      %v5 = arith.subi %end, %c1 : i64
      %v6 = arith.subi %v5, %k2 : i64
      %x7 = func.call @bd_ld32(%cps, %v6) : (!llvm.ptr, i64) -> i64
      %bc8 = func.call @bd_class(%x7) : (i64) -> i64
      %b9 = arith.cmpi eq, %bc8, %bc_s : i64
      %b10 = arith.cmpi eq, %bc8, %bc_b : i64
      %b11 = arith.ori %b9, %b10 : i1
      %b12 = arith.cmpi eq, %bc8, %bc_ws : i64
      %b13 = arith.cmpi eq, %bc8, %bc_fsi : i64
      %b14 = arith.cmpi eq, %bc8, %bc_lri : i64
      %b15 = arith.cmpi eq, %bc8, %bc_rli : i64
      %b16 = arith.cmpi eq, %bc8, %bc_pdi : i64
      %b17 = arith.ori %b12, %b13 : i1
      %b18 = arith.ori %b17, %b14 : i1
      %b19 = arith.ori %b18, %b15 : i1
      %b20 = arith.ori %b19, %b16 : i1
      %rm21 = func.call @bd_removed(%bc8) : (i64) -> i1
      %b22 = arith.ori %b20, %rm21 : i1
      %b23 = arith.andi %b22, %a4 : i1
      %b24 = arith.ori %b11, %b23 : i1
      scf.if %b24 {
        func.call @bd_st8(%lev, %v6, %para) : (!llvm.ptr, i64, i64) -> ()
      }
      %b25 = arith.andi %b22, %a4 : i1
      %b26 = arith.ori %b11, %b25 : i1
      scf.yield %b26 : i1
    }
    // L2: from the highest level down to the lowest odd level, reverse
    // every maximal run of positions at that level or higher.
    %f28:2 = scf.for %k27 = %c0 to %v1 step %c1 iter_args(%a29 = %c0, %a30 = %c127) -> (i64, i64) : i64 {
      %v31 = arith.addi %start, %k27 : i64
      func.call @bd_st32(%map, %k27, %v31) : (!llvm.ptr, i64, i64) -> ()
      %x32 = func.call @bd_ld8(%lev, %v31) : (!llvm.ptr, i64) -> i64
      %v33 = arith.andi %x32, %c1 : i64
      %b34 = arith.cmpi ne, %v33, %c0 : i64
      %b35 = arith.cmpi slt, %x32, %a30 : i64
      %b36 = arith.andi %b34, %b35 : i1
      %s37 = arith.select %b36, %x32, %a30 : i64
      %b38 = arith.cmpi sgt, %x32, %a29 : i64
      %s39 = arith.select %b38, %x32, %a29 : i64
      scf.yield %s39, %s37 : i64, i64
    }
    %w40:1 = scf.while (%lvl = %f28#0) : (i64) -> (i64) {
      %b41 = arith.cmpi sge, %lvl, %f28#1 : i64
      scf.condition(%b41) %lvl : i64
    } do {
    ^bb0(%lvl_: i64):
      %w42:1 = scf.while (%rklvl_ = %c0) : (i64) -> (i64) {
        %b43 = arith.cmpi slt, %rklvl_, %v1 : i64
        scf.condition(%b43) %rklvl_ : i64
      } do {
      ^bb0(%rklvl__: i64):
        %x44 = func.call @bd_ld32(%map, %rklvl__) : (!llvm.ptr, i64) -> i64
        %x45 = func.call @bd_ld8(%lev, %x44) : (!llvm.ptr, i64) -> i64
        %b46 = arith.cmpi sge, %x45, %lvl_ : i64
        %i47 = scf.if %b46 -> (i64) {
          %w48:1 = scf.while (%rerklvl__ = %rklvl__) : (i64) -> (i64) {
            %b49 = arith.cmpi slt, %rerklvl__, %v1 : i64
            %i50 = scf.if %b49 -> (i1) {
              %x51 = func.call @bd_ld32(%map, %rerklvl__) : (!llvm.ptr, i64) -> i64
              %x52 = func.call @bd_ld8(%lev, %x51) : (!llvm.ptr, i64) -> i64
              %b53 = arith.cmpi sge, %x52, %lvl_ : i64
              scf.yield %b53 : i1
            } else {
              scf.yield %false : i1
            }
            scf.condition(%i50) %rerklvl__ : i64
          } do {
          ^bb0(%rerklvl___: i64):
            %v54 = arith.addi %rerklvl___, %c1 : i64
            scf.yield %v54 : i64
          }
          // Swap map[k + j] and map[e - 1 - j] for j < (e - k) / 2.
          %v55 = arith.subi %w48#0, %rklvl__ : i64
          %v56 = arith.shrui %v55, %c1 : i64
          scf.for %k57 = %c0 to %v56 step %c1 : i64 {
            %v58 = arith.addi %rklvl__, %k57 : i64
            %v59 = arith.subi %w48#0, %c1 : i64
            %v60 = arith.subi %v59, %k57 : i64
            %x61 = func.call @bd_ld32(%map, %v58) : (!llvm.ptr, i64) -> i64
            %x62 = func.call @bd_ld32(%map, %v60) : (!llvm.ptr, i64) -> i64
            func.call @bd_st32(%map, %v58, %x62) : (!llvm.ptr, i64, i64) -> ()
            func.call @bd_st32(%map, %v60, %x61) : (!llvm.ptr, i64, i64) -> ()
          }
          scf.yield %w48#0 : i64
        } else {
          %v63 = arith.addi %rklvl__, %c1 : i64
          scf.yield %v63 : i64
        }
        scf.yield %i47 : i64
      }
      %v64 = arith.subi %lvl_, %c1 : i64
      scf.yield %v64 : i64
    }
    return %c0 : i64
  }
}
