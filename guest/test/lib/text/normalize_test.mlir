// UAX #15 conformance of the canonical normalization data: NFD and NFC
// (Unicode §3.11) built here from ucd_decompose, ucd_compose and the CCC
// field of ucd_props are checked against NormalizationTest of Unicode
// 18.0.0 (vectors from `r0-gen ucdtest`); prints the pass counts.
module {
  llvm.mlir.global external constant @ucdt_nf_count() : i64
  llvm.mlir.global external constant @ucdt_nf_off() : !llvm.array<0 x i32>
  llvm.mlir.global external constant @ucdt_nf_cp() : !llvm.array<0 x i32>
  llvm.mlir.global external constant @ucdt_nf_part1() : !llvm.array<0 x i32>
  llvm.mlir.global external constant @ucdt_nf_part1_count() : i64
  llvm.mlir.global internal constant @ut_name_nf("ucd NormalizationTest\00")
  llvm.mlir.global internal constant @ut_name_nf1("ucd NormalizationTest unlisted code points\00")
  func.func private @ucdt_report(!llvm.ptr, i64, i64) -> i64
  func.func private @ucd_props(i64) -> i64
  func.func private @ucd_decompose(i64, !llvm.ptr) -> i64
  func.func private @ucd_compose(i64, i64) -> i64

  // Canonical_Combining_Class of cp.
  func.func private @nf_ccc(%cp: i64) -> i64 {
    %ccc_shift = layout.constant @UCD_CCC_SHIFT
    %ccc_mask = layout.constant @UCD_CCC_MASK
    %rec1 = func.call @ucd_props(%cp) : (i64) -> i64
    %v2 = arith.shrui %rec1, %ccc_shift : i64
    %v3 = arith.andi %v2, %ccc_mask : i64
    return %v3 : i64
  }

  // NFD (Unicode §3.11 D118): the full canonical decomposition of every
  // code point (ucd_decompose), then the canonical ordering algorithm (D109):
  // a stable insertion sort by CCC that never moves a character across a
  // starter.  Returns the length at dst.
  func.func private @nf_nfd(%src: !llvm.ptr, %n: i64, %dst: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %false = arith.constant false
    %f2:1 = scf.for %k1 = %c0 to %n step %c1 iter_args(%a3 = %c0) -> (i64) : i64 {
      %q4 = llvm.getelementptr %src[%k1] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      %l5 = llvm.load %q4 : !llvm.ptr -> i32
      %e6 = arith.extsi %l5 : i32 to i64
      %d7 = llvm.getelementptr %dst[%a3] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      %k8 = func.call @ucd_decompose(%e6, %d7) : (i64, !llvm.ptr) -> i64
      %v9 = arith.addi %a3, %k8 : i64
      scf.yield %v9 : i64
    }
    scf.for %k10 = %c1 to %f2#0 step %c1 : i64 {
      %w11:1 = scf.while (%sjk10 = %k10) : (i64) -> (i64) {
        %b12 = arith.cmpi sgt, %sjk10, %c0 : i64
        %i13 = scf.if %b12 -> (i1) {
          %q14 = llvm.getelementptr %dst[%sjk10] : (!llvm.ptr, i64) -> !llvm.ptr, i32
          %l15 = llvm.load %q14 : !llvm.ptr -> i32
          %e16 = arith.extsi %l15 : i32 to i64
          %cc17 = func.call @nf_ccc(%e16) : (i64) -> i64
          %v18 = arith.subi %sjk10, %c1 : i64
          %q19 = llvm.getelementptr %dst[%v18] : (!llvm.ptr, i64) -> !llvm.ptr, i32
          %l20 = llvm.load %q19 : !llvm.ptr -> i32
          %e21 = arith.extsi %l20 : i32 to i64
          %cc22 = func.call @nf_ccc(%e21) : (i64) -> i64
          %b23 = arith.cmpi ne, %cc17, %c0 : i64
          %b24 = arith.cmpi sgt, %cc22, %cc17 : i64
          %b25 = arith.andi %b23, %b24 : i1
          scf.yield %b25 : i1
        } else {
          scf.yield %false : i1
        }
        scf.condition(%i13) %sjk10 : i64
      } do {
      ^bb0(%sjk10_: i64):
        %v26 = arith.subi %sjk10_, %c1 : i64
        %q27 = llvm.getelementptr %dst[%v26] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %l28 = llvm.load %q27 : !llvm.ptr -> i32
        %e29 = arith.extsi %l28 : i32 to i64
        %q30 = llvm.getelementptr %dst[%sjk10_] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %l31 = llvm.load %q30 : !llvm.ptr -> i32
        %e32 = arith.extsi %l31 : i32 to i64
        %q33 = llvm.getelementptr %dst[%v26] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %t34 = arith.trunci %e32 : i64 to i32
        llvm.store %t34, %q33 : i32, !llvm.ptr
        %q35 = llvm.getelementptr %dst[%sjk10_] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %t36 = arith.trunci %e29 : i64 to i32
        llvm.store %t36, %q35 : i32, !llvm.ptr
        scf.yield %v26 : i64
      }
    }
    return %f2#0 : i64
  }

  // NFC (D120): NFD, then the canonical composition algorithm (D117): a
  // character joins the last starter when ucd_compose has their primary
  // composite and no character between them blocks it (has CCC 0 or a CCC
  // not below its own); as in the UAX #15 sample code, a leading non-starter
  // blocks everything after it.
  func.func private @nf_nfc(%src: !llvm.ptr, %n: i64, %dst: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %c256 = arith.constant 256 : i64
    %m1 = func.call @nf_nfd(%src, %n, %dst) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %b2 = arith.cmpi eq, %m1, %c0 : i64
    %i3 = scf.if %b2 -> (i64) {
      scf.yield %c0 : i64
    } else {
      %q4 = llvm.getelementptr %dst[%c0] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      %l5 = llvm.load %q4 : !llvm.ptr -> i32
      %e6 = arith.extsi %l5 : i32 to i64
      %cc7 = func.call @nf_ccc(%e6) : (i64) -> i64
      %b8 = arith.cmpi ne, %cc7, %c0 : i64
      %s9 = arith.select %b8, %c256, %c0 : i64
      %f11:4 = scf.for %k10 = %c1 to %m1 step %c1 iter_args(%a12 = %c0, %a13 = %e6, %a14 = %s9, %a15 = %c1) -> (i64, i64, i64, i64) : i64 {
        %q16 = llvm.getelementptr %dst[%k10] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %l17 = llvm.load %q16 : !llvm.ptr -> i32
        %e18 = arith.extsi %l17 : i32 to i64
        %cc19 = func.call @nf_ccc(%e18) : (i64) -> i64
        %x20 = func.call @ucd_compose(%a13, %e18) : (i64, i64) -> i64
        %b21 = arith.cmpi ne, %x20, %cm1 : i64
        %b22 = arith.cmpi slt, %a14, %cc19 : i64
        %b23 = arith.cmpi eq, %a14, %c0 : i64
        %b24 = arith.ori %b22, %b23 : i1
        %b25 = arith.andi %b21, %b24 : i1
        %i26:4 = scf.if %b25 -> (i64, i64, i64, i64) {
          %q27 = llvm.getelementptr %dst[%a12] : (!llvm.ptr, i64) -> !llvm.ptr, i32
          %t28 = arith.trunci %x20 : i64 to i32
          llvm.store %t28, %q27 : i32, !llvm.ptr
          scf.yield %a12, %x20, %a14, %a15 : i64, i64, i64, i64
        } else {
          %b29 = arith.cmpi eq, %cc19, %c0 : i64
          %q30 = llvm.getelementptr %dst[%a15] : (!llvm.ptr, i64) -> !llvm.ptr, i32
          %t31 = arith.trunci %e18 : i64 to i32
          llvm.store %t31, %q30 : i32, !llvm.ptr
          %s32 = arith.select %b29, %a15, %a12 : i64
          %s33 = arith.select %b29, %e18, %a13 : i64
          %v34 = arith.addi %a15, %c1 : i64
          scf.yield %s32, %s33, %cc19, %v34 : i64, i64, i64, i64
        }
        scf.yield %i26#0, %i26#1, %i26#2, %i26#3 : i64, i64, i64, i64
      }
      scf.yield %f11#3 : i64
    }
    return %i3 : i64
  }

  // NFC (nfc) or NFD of src[0..n) equals want[0..wn).
  func.func private @nf_check(%src: !llvm.ptr, %n: i64, %want: !llvm.ptr, %wn: i64, %nfc: i1, %buf: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %true = arith.constant true
    %false = arith.constant false
    %i1 = scf.if %nfc -> (i64) {
      %m2 = func.call @nf_nfc(%src, %n, %buf) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      scf.yield %m2 : i64
    } else {
      %m3 = func.call @nf_nfd(%src, %n, %buf) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      scf.yield %m3 : i64
    }
    %b4 = arith.cmpi eq, %i1, %wn : i64
    %i5 = scf.if %b4 -> (i1) {
      %f7:1 = scf.for %k6 = %c0 to %i1 step %c1 iter_args(%a8 = %true) -> (i1) : i64 {
        %q9 = llvm.getelementptr %buf[%k6] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %l10 = llvm.load %q9 : !llvm.ptr -> i32
        %e11 = arith.extsi %l10 : i32 to i64
        %q12 = llvm.getelementptr %want[%k6] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %l13 = llvm.load %q12 : !llvm.ptr -> i32
        %e14 = arith.extsi %l13 : i32 to i64
        %b15 = arith.cmpi eq, %e11, %e14 : i64
        %b16 = arith.andi %a8, %b15 : i1
        scf.yield %b16 : i1
      }
      scf.yield %f7#0 : i1
    } else {
      scf.yield %false : i1
    }
    return %i5 : i1
  }

  // NormalizationTest-18.0.0, all parts, canonical forms (UAX #15 §16
  // invariants): c2 = NFC(c1) = NFC(c2) = NFC(c3), c4 = NFC(c4) = NFC(c5),
  // c3 = NFD(c1) = NFD(c2) = NFD(c3), c5 = NFD(c4) = NFD(c5), with NFD and
  // NFC built from ucd_decompose, ucd_compose and the CCC of ucd_props.
  func.func @test_normalize_conformance() -> i64 attributes {test.cases = "base", test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %c64 = arith.constant 64 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %true = arith.constant true
    %false = arith.constant false
    %c512 = arith.constant 512 : i64
    %buf = llvm.alloca %c512 x i32 : (i64) -> !llvm.ptr
    %g1 = llvm.mlir.addressof @ucdt_nf_count : !llvm.ptr
    %n2 = llvm.load %g1 : !llvm.ptr -> i64
    %g3 = llvm.mlir.addressof @ucdt_nf_off : !llvm.ptr
    %g4 = llvm.mlir.addressof @ucdt_nf_cp : !llvm.ptr
    %f6:1 = scf.for %k5 = %c0 to %n2 step %c1 iter_args(%a7 = %c0) -> (i64) : i64 {
      %v8 = arith.muli %k5, %c5 : i64
      %v9 = arith.addi %v8, %c0 : i64
      %q10 = llvm.getelementptr %g3[%v9] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      %l11 = llvm.load %q10 : !llvm.ptr -> i32
      %e12 = arith.extsi %l11 : i32 to i64
      %v13 = arith.addi %v8, %c1 : i64
      %q14 = llvm.getelementptr %g3[%v13] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      %l15 = llvm.load %q14 : !llvm.ptr -> i32
      %e16 = arith.extsi %l15 : i32 to i64
      %v17 = arith.addi %v8, %c2 : i64
      %q18 = llvm.getelementptr %g3[%v17] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      %l19 = llvm.load %q18 : !llvm.ptr -> i32
      %e20 = arith.extsi %l19 : i32 to i64
      %v21 = arith.addi %v8, %c3 : i64
      %q22 = llvm.getelementptr %g3[%v21] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      %l23 = llvm.load %q22 : !llvm.ptr -> i32
      %e24 = arith.extsi %l23 : i32 to i64
      %v25 = arith.addi %v8, %c4 : i64
      %q26 = llvm.getelementptr %g3[%v25] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      %l27 = llvm.load %q26 : !llvm.ptr -> i32
      %e28 = arith.extsi %l27 : i32 to i64
      %v29 = arith.addi %v8, %c5 : i64
      %q30 = llvm.getelementptr %g3[%v29] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      %l31 = llvm.load %q30 : !llvm.ptr -> i32
      %e32 = arith.extsi %l31 : i32 to i64
      %col33 = llvm.getelementptr %g4[%e12] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      %v34 = arith.subi %e16, %e12 : i64
      %col35 = llvm.getelementptr %g4[%e16] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      %v36 = arith.subi %e20, %e16 : i64
      %col37 = llvm.getelementptr %g4[%e20] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      %v38 = arith.subi %e24, %e20 : i64
      %col39 = llvm.getelementptr %g4[%e24] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      %v40 = arith.subi %e28, %e24 : i64
      %col41 = llvm.getelementptr %g4[%e28] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      %v42 = arith.subi %e32, %e28 : i64
      %b43 = arith.cmpi sle, %v34, %c64 : i64
      %b44 = arith.cmpi sle, %v36, %c64 : i64
      %b45 = arith.cmpi sle, %v38, %c64 : i64
      %b46 = arith.cmpi sle, %v40, %c64 : i64
      %b47 = arith.cmpi sle, %v42, %c64 : i64
      %b48 = arith.andi %b43, %b44 : i1
      %b49 = arith.andi %b48, %b45 : i1
      %b50 = arith.andi %b49, %b46 : i1
      %b51 = arith.andi %b50, %b47 : i1
      %i52 = scf.if %b51 -> (i1) {
        %ok53 = func.call @nf_check(%col33, %v34, %col35, %v36, %true, %buf) : (!llvm.ptr, i64, !llvm.ptr, i64, i1, !llvm.ptr) -> i1
        %b54 = arith.andi %true, %ok53 : i1
        %ok55 = func.call @nf_check(%col35, %v36, %col35, %v36, %true, %buf) : (!llvm.ptr, i64, !llvm.ptr, i64, i1, !llvm.ptr) -> i1
        %b56 = arith.andi %b54, %ok55 : i1
        %ok57 = func.call @nf_check(%col37, %v38, %col35, %v36, %true, %buf) : (!llvm.ptr, i64, !llvm.ptr, i64, i1, !llvm.ptr) -> i1
        %b58 = arith.andi %b56, %ok57 : i1
        %ok59 = func.call @nf_check(%col39, %v40, %col39, %v40, %true, %buf) : (!llvm.ptr, i64, !llvm.ptr, i64, i1, !llvm.ptr) -> i1
        %b60 = arith.andi %b58, %ok59 : i1
        %ok61 = func.call @nf_check(%col41, %v42, %col39, %v40, %true, %buf) : (!llvm.ptr, i64, !llvm.ptr, i64, i1, !llvm.ptr) -> i1
        %b62 = arith.andi %b60, %ok61 : i1
        %ok63 = func.call @nf_check(%col33, %v34, %col37, %v38, %false, %buf) : (!llvm.ptr, i64, !llvm.ptr, i64, i1, !llvm.ptr) -> i1
        %b64 = arith.andi %b62, %ok63 : i1
        %ok65 = func.call @nf_check(%col35, %v36, %col37, %v38, %false, %buf) : (!llvm.ptr, i64, !llvm.ptr, i64, i1, !llvm.ptr) -> i1
        %b66 = arith.andi %b64, %ok65 : i1
        %ok67 = func.call @nf_check(%col37, %v38, %col37, %v38, %false, %buf) : (!llvm.ptr, i64, !llvm.ptr, i64, i1, !llvm.ptr) -> i1
        %b68 = arith.andi %b66, %ok67 : i1
        %ok69 = func.call @nf_check(%col39, %v40, %col41, %v42, %false, %buf) : (!llvm.ptr, i64, !llvm.ptr, i64, i1, !llvm.ptr) -> i1
        %b70 = arith.andi %b68, %ok69 : i1
        %ok71 = func.call @nf_check(%col41, %v42, %col41, %v42, %false, %buf) : (!llvm.ptr, i64, !llvm.ptr, i64, i1, !llvm.ptr) -> i1
        %b72 = arith.andi %b70, %ok71 : i1
        scf.yield %b72 : i1
      } else {
        scf.yield %false : i1
      }
      %s73 = arith.select %i52, %c0, %c1 : i64
      %v74 = arith.addi %a7, %s73 : i64
      scf.yield %v74 : i64
    }
    %g75 = llvm.mlir.addressof @ut_name_nf : !llvm.ptr
    %r76 = func.call @ucdt_report(%g75, %n2, %f6#0) : (!llvm.ptr, i64, i64) -> i64
    return %r76 : i64
  }

  // NormalizationTest-18.0.0 invariant 2: every code point X not listed in
  // Part 1 is its own NFD and NFC; with no other code point around it this
  // means ucd_decompose(X) = X (which also leaves nothing to compose).
  func.func @test_normalize_unlisted() -> i64 attributes {test.cases = "base", test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %cm1 = arith.constant -1 : i64
    %space = arith.constant 1114112 : i64
    %out = llvm.alloca %c4 x i32 : (i64) -> !llvm.ptr
    %g1 = llvm.mlir.addressof @ucdt_nf_part1_count : !llvm.ptr
    %n2 = llvm.load %g1 : !llvm.ptr -> i64
    %g3 = llvm.mlir.addressof @ucdt_nf_part1 : !llvm.ptr
    %f5:2 = scf.for %k4 = %c0 to %space step %c1 iter_args(%a6 = %c0, %a7 = %c0) -> (i64, i64) : i64 {
      %b8 = arith.cmpi slt, %a6, %n2 : i64
      %i9 = scf.if %b8 -> (i64) {
        %q10 = llvm.getelementptr %g3[%a6] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %l11 = llvm.load %q10 : !llvm.ptr -> i32
        %e12 = arith.extsi %l11 : i32 to i64
        scf.yield %e12 : i64
      } else {
        scf.yield %cm1 : i64
      }
      %b13 = arith.cmpi eq, %i9, %k4 : i64
      %i14 = scf.if %b13 -> (i64) {
        scf.yield %a7 : i64
      } else {
        %k15 = func.call @ucd_decompose(%k4, %out) : (i64, !llvm.ptr) -> i64
        %q16 = llvm.getelementptr %out[%c0] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %l17 = llvm.load %q16 : !llvm.ptr -> i32
        %e18 = arith.extsi %l17 : i32 to i64
        %b19 = arith.cmpi eq, %k15, %c1 : i64
        %b20 = arith.cmpi eq, %e18, %k4 : i64
        %b21 = arith.andi %b19, %b20 : i1
        %s22 = arith.select %b21, %c0, %c1 : i64
        %v23 = arith.addi %a7, %s22 : i64
        scf.yield %v23 : i64
      }
      %v24 = arith.addi %a6, %c1 : i64
      %s25 = arith.select %b13, %v24, %a6 : i64
      scf.yield %s25, %i14 : i64, i64
    }
    %g26 = llvm.mlir.addressof @ut_name_nf1 : !llvm.ptr
    %v27 = arith.subi %space, %n2 : i64
    %r28 = func.call @ucdt_report(%g26, %v27, %f5#1) : (!llvm.ptr, i64, i64) -> i64
    return %r28 : i64
  }
}
