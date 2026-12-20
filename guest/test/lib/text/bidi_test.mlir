// UAX #9 conformance: the BidiCharacterTest subset of Unicode 18.0.0 that
// tools/ucd_fetch.sh keeps (vectors from `r0-gen ucdtest`); prints the
// pass count.
module {
  llvm.mlir.global external constant @ucdt_bidi_count() : i64
  llvm.mlir.global external constant @ucdt_bidi_off() : !llvm.array<0 x i32>
  llvm.mlir.global external constant @ucdt_bidi_cp() : !llvm.array<0 x i32>
  llvm.mlir.global external constant @ucdt_bidi_dir() : !llvm.array<0 x i8>
  llvm.mlir.global external constant @ucdt_bidi_para() : !llvm.array<0 x i8>
  llvm.mlir.global external constant @ucdt_bidi_lev() : !llvm.array<0 x i8>
  llvm.mlir.global external constant @ucdt_bidi_ordoff() : !llvm.array<0 x i32>
  llvm.mlir.global external constant @ucdt_bidi_ord() : !llvm.array<0 x i32>
  llvm.mlir.global internal constant @ut_name_bidi("ucd BidiCharacterTest\00")
  func.func private @ucdt_report(!llvm.ptr, i64, i64) -> i64
  func.func private @bidi_levels(!llvm.ptr, i64, i64, !llvm.ptr) -> i64
  func.func private @bidi_line(!llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64

  // BidiCharacterTest-18.0.0 (the subset tools/ucd_fetch.sh keeps): the
  // paragraph level of bidi_levels, the levels after bidi_line's L1 (X9-removed
  // characters, 'x' in the file, are not compared) and the visual order of
  // bidi_line's map without the removed characters.
  func.func @test_bidi_conformance() -> i64 attributes {test.cases = "base", test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c256 = arith.constant 256 : i64
    %cm1 = arith.constant -1 : i64
    %false = arith.constant false
    %lev = llvm.alloca %c256 x i8 : (i64) -> !llvm.ptr
    %map = llvm.alloca %c256 x i32 : (i64) -> !llvm.ptr
    %g1 = llvm.mlir.addressof @ucdt_bidi_count : !llvm.ptr
    %n2 = llvm.load %g1 : !llvm.ptr -> i64
    %g3 = llvm.mlir.addressof @ucdt_bidi_off : !llvm.ptr
    %g4 = llvm.mlir.addressof @ucdt_bidi_cp : !llvm.ptr
    %g5 = llvm.mlir.addressof @ucdt_bidi_dir : !llvm.ptr
    %g6 = llvm.mlir.addressof @ucdt_bidi_para : !llvm.ptr
    %g7 = llvm.mlir.addressof @ucdt_bidi_lev : !llvm.ptr
    %g8 = llvm.mlir.addressof @ucdt_bidi_ordoff : !llvm.ptr
    %g9 = llvm.mlir.addressof @ucdt_bidi_ord : !llvm.ptr
    %f11:1 = scf.for %k10 = %c0 to %n2 step %c1 iter_args(%a12 = %c0) -> (i64) : i64 {
      %q13 = llvm.getelementptr %g3[%k10] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      %l14 = llvm.load %q13 : !llvm.ptr -> i32
      %e15 = arith.extsi %l14 : i32 to i64
      %v16 = arith.addi %k10, %c1 : i64
      %q17 = llvm.getelementptr %g3[%v16] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      %l18 = llvm.load %q17 : !llvm.ptr -> i32
      %e19 = arith.extsi %l18 : i32 to i64
      %v20 = arith.subi %e19, %e15 : i64
      %b21 = arith.cmpi sle, %v20, %c256 : i64
      %i22 = scf.if %b21 -> (i1) {
        %cp023 = llvm.getelementptr %g4[%e15] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %q24 = llvm.getelementptr %g5[%k10] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %l25 = llvm.load %q24 : !llvm.ptr -> i8
        %e26 = arith.extsi %l25 : i8 to i64
        %para27 = func.call @bidi_levels(%cp023, %v20, %e26, %lev) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
        %q28 = llvm.getelementptr %g6[%k10] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %l29 = llvm.load %q28 : !llvm.ptr -> i8
        %e30 = arith.extsi %l29 : i8 to i64
        %b31 = arith.cmpi eq, %para27, %e30 : i64
        func.call @bidi_line(%cp023, %lev, %para27, %c0, %v20, %map) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
        %f33:1 = scf.for %k32 = %c0 to %v20 step %c1 iter_args(%a34 = %b31) -> (i1) : i64 {
          %v35 = arith.addi %e15, %k32 : i64
          %q36 = llvm.getelementptr %g7[%v35] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %l37 = llvm.load %q36 : !llvm.ptr -> i8
          %e38 = arith.extsi %l37 : i8 to i64
          %q39 = llvm.getelementptr %lev[%k32] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %l40 = llvm.load %q39 : !llvm.ptr -> i8
          %e41 = arith.extsi %l40 : i8 to i64
          %b42 = arith.cmpi slt, %e38, %c0 : i64
          %b43 = arith.cmpi eq, %e38, %e41 : i64
          %b44 = arith.ori %b42, %b43 : i1
          %b45 = arith.andi %a34, %b44 : i1
          scf.yield %b45 : i1
        }
        %q46 = llvm.getelementptr %g8[%k10] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %l47 = llvm.load %q46 : !llvm.ptr -> i32
        %e48 = arith.extsi %l47 : i32 to i64
        %v49 = arith.addi %k10, %c1 : i64
        %q50 = llvm.getelementptr %g8[%v49] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %l51 = llvm.load %q50 : !llvm.ptr -> i32
        %e52 = arith.extsi %l51 : i32 to i64
        %f54:2 = scf.for %k53 = %c0 to %v20 step %c1 iter_args(%a55 = %e48, %a56 = %f33#0) -> (i64, i1) : i64 {
          %q57 = llvm.getelementptr %map[%k53] : (!llvm.ptr, i64) -> !llvm.ptr, i32
          %l58 = llvm.load %q57 : !llvm.ptr -> i32
          %e59 = arith.extsi %l58 : i32 to i64
          %v60 = arith.addi %e15, %e59 : i64
          %q61 = llvm.getelementptr %g7[%v60] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %l62 = llvm.load %q61 : !llvm.ptr -> i8
          %e63 = arith.extsi %l62 : i8 to i64
          %b64 = arith.cmpi sge, %e63, %c0 : i64
          %i65:2 = scf.if %b64 -> (i64, i1) {
            %b66 = arith.cmpi slt, %a55, %e52 : i64
            %i67 = scf.if %b66 -> (i64) {
              %q68 = llvm.getelementptr %g9[%a55] : (!llvm.ptr, i64) -> !llvm.ptr, i32
              %l69 = llvm.load %q68 : !llvm.ptr -> i32
              %e70 = arith.extsi %l69 : i32 to i64
              scf.yield %e70 : i64
            } else {
              scf.yield %cm1 : i64
            }
            %v71 = arith.addi %a55, %c1 : i64
            %b72 = arith.cmpi eq, %i67, %e59 : i64
            %b73 = arith.andi %a56, %b72 : i1
            scf.yield %v71, %b73 : i64, i1
          } else {
            scf.yield %a55, %a56 : i64, i1
          }
          scf.yield %i65#0, %i65#1 : i64, i1
        }
        %b74 = arith.cmpi eq, %f54#0, %e52 : i64
        %b75 = arith.andi %f54#1, %b74 : i1
        scf.yield %b75 : i1
      } else {
        scf.yield %false : i1
      }
      %s76 = arith.select %i22, %c0, %c1 : i64
      %v77 = arith.addi %a12, %s76 : i64
      scf.yield %v77 : i64
    }
    %g78 = llvm.mlir.addressof @ut_name_bidi : !llvm.ptr
    %r79 = func.call @ucdt_report(%g78, %n2, %f11#0) : (!llvm.ptr, i64, i64) -> i64
    return %r79 : i64
  }
}
