// UAX #29 conformance: GraphemeBreakTest and WordBreakTest of Unicode
// 18.0.0 in full (vectors from `r0-gen ucdtest`), both iteration
// directions; prints the pass counts.
module {
  llvm.mlir.global external constant @ucdt_gb_count() : i64
  llvm.mlir.global external constant @ucdt_gb_off() : !llvm.array<0 x i32>
  llvm.mlir.global external constant @ucdt_gb_cp() : !llvm.array<0 x i32>
  llvm.mlir.global external constant @ucdt_gb_brk() : !llvm.array<0 x i8>
  llvm.mlir.global external constant @ucdt_wb_count() : i64
  llvm.mlir.global external constant @ucdt_wb_off() : !llvm.array<0 x i32>
  llvm.mlir.global external constant @ucdt_wb_cp() : !llvm.array<0 x i32>
  llvm.mlir.global external constant @ucdt_wb_brk() : !llvm.array<0 x i8>
  llvm.mlir.global internal constant @ut_name_gb("ucd GraphemeBreakTest\00")
  llvm.mlir.global internal constant @ut_name_wb("ucd WordBreakTest\00")
  func.func private @ucdt_encode(!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
  func.func private @ucdt_report(!llvm.ptr, i64, i64) -> i64
  func.func private @gc_next(!llvm.ptr, i64, i64) -> i64
  func.func private @gc_prev(!llvm.ptr, i64, i64) -> i64
  func.func private @wb_next(!llvm.ptr, i64, i64) -> i64
  func.func private @wb_prev(!llvm.ptr, i64, i64) -> i64
  func.func private @wb_is_word(!llvm.ptr, i64, i64, i64) -> i1

  // GraphemeBreakTest-18.0.0 (all cases): gc_next from the start and
  // gc_prev from the end stop exactly at the expected boundaries.
  func.func @test_segment_grapheme_conformance() -> i64 attributes {test.cases = "base", test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %c256 = arith.constant 256 : i64
    %true = arith.constant true
    %false = arith.constant false
    %cbuf = arith.constant 1024 : i64
    %cpos = arith.constant 257 : i64
    %buf = llvm.alloca %cbuf x i8 : (i64) -> !llvm.ptr
    %pos = llvm.alloca %cpos x i64 : (i64) -> !llvm.ptr
    %g1 = llvm.mlir.addressof @ucdt_gb_count : !llvm.ptr
    %n2 = llvm.load %g1 : !llvm.ptr -> i64
    %g3 = llvm.mlir.addressof @ucdt_gb_off : !llvm.ptr
    %g4 = llvm.mlir.addressof @ucdt_gb_cp : !llvm.ptr
    %g5 = llvm.mlir.addressof @ucdt_gb_brk : !llvm.ptr
    %f7:1 = scf.for %k6 = %c0 to %n2 step %c1 iter_args(%a8 = %c0) -> (i64) : i64 {
      %q9 = llvm.getelementptr %g3[%k6] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      %l10 = llvm.load %q9 : !llvm.ptr -> i32
      %e11 = arith.extsi %l10 : i32 to i64
      %v12 = arith.addi %k6, %c1 : i64
      %q13 = llvm.getelementptr %g3[%v12] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      %l14 = llvm.load %q13 : !llvm.ptr -> i32
      %e15 = arith.extsi %l14 : i32 to i64
      %v16 = arith.subi %e15, %e11 : i64
      %v17 = arith.addi %e11, %k6 : i64
      %b18 = arith.cmpi sle, %v16, %c256 : i64
      %i19 = scf.if %b18 -> (i1) {
        %len20 = func.call @ucdt_encode(%g4, %e11, %v16, %buf, %pos) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
        // Forward: every gc_next from 0 lands on the next expected boundary.
        %w21:3 = scf.while (%fpk6 = %c0, %fkk6 = %c0, %fok6 = %true) : (i64, i64, i1) -> (i64, i64, i1) {
          %b22 = arith.cmpi slt, %fpk6, %len20 : i64
          %b23 = arith.andi %fok6, %b22 : i1
          scf.condition(%b23) %fpk6, %fkk6, %fok6 : i64, i64, i1
        } do {
        ^bb0(%fpk6_: i64, %fkk6_: i64, %fok6_: i1):
          %q24 = func.call @gc_next(%buf, %len20, %fpk6_) : (!llvm.ptr, i64, i64) -> i64
          %v25 = arith.addi %fkk6_, %c1 : i64
          %w26:1 = scf.while (%fjk6 = %v25) : (i64) -> (i64) {
            %b27 = arith.cmpi slt, %fjk6, %v16 : i64
            %i28 = scf.if %b27 -> (i1) {
              %v29 = arith.addi %v17, %fjk6 : i64
              %q30 = llvm.getelementptr %g5[%v29] : (!llvm.ptr, i64) -> !llvm.ptr, i8
              %l31 = llvm.load %q30 : !llvm.ptr -> i8
              %e32 = arith.extsi %l31 : i8 to i64
              %b33 = arith.cmpi eq, %e32, %c0 : i64
              scf.yield %b33 : i1
            } else {
              scf.yield %false : i1
            }
            scf.condition(%i28) %fjk6 : i64
          } do {
          ^bb0(%fjk6_: i64):
            %v34 = arith.addi %fjk6_, %c1 : i64
            scf.yield %v34 : i64
          }
          %q35 = llvm.getelementptr %pos[%w26#0] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %l36 = llvm.load %q35 : !llvm.ptr -> i64
          %b37 = arith.cmpi eq, %q24, %l36 : i64
          %b38 = arith.andi %fok6_, %b37 : i1
          scf.yield %q24, %w26#0, %b38 : i64, i64, i1
        }
        // Backward: every gc_prev from the end lands on the previous one.
        %w39:3 = scf.while (%bpk6 = %len20, %bkk6 = %v16, %bok6 = %w21#2) : (i64, i64, i1) -> (i64, i64, i1) {
          %b40 = arith.cmpi sgt, %bpk6, %c0 : i64
          %b41 = arith.andi %bok6, %b40 : i1
          scf.condition(%b41) %bpk6, %bkk6, %bok6 : i64, i64, i1
        } do {
        ^bb0(%bpk6_: i64, %bkk6_: i64, %bok6_: i1):
          %q42 = func.call @gc_prev(%buf, %len20, %bpk6_) : (!llvm.ptr, i64, i64) -> i64
          %v43 = arith.subi %bkk6_, %c1 : i64
          %w44:1 = scf.while (%bjk6 = %v43) : (i64) -> (i64) {
            %b45 = arith.cmpi sgt, %bjk6, %c0 : i64
            %i46 = scf.if %b45 -> (i1) {
              %v47 = arith.addi %v17, %bjk6 : i64
              %q48 = llvm.getelementptr %g5[%v47] : (!llvm.ptr, i64) -> !llvm.ptr, i8
              %l49 = llvm.load %q48 : !llvm.ptr -> i8
              %e50 = arith.extsi %l49 : i8 to i64
              %b51 = arith.cmpi eq, %e50, %c0 : i64
              scf.yield %b51 : i1
            } else {
              scf.yield %false : i1
            }
            scf.condition(%i46) %bjk6 : i64
          } do {
          ^bb0(%bjk6_: i64):
            %v52 = arith.subi %bjk6_, %c1 : i64
            scf.yield %v52 : i64
          }
          %q53 = llvm.getelementptr %pos[%w44#0] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %l54 = llvm.load %q53 : !llvm.ptr -> i64
          %b55 = arith.cmpi eq, %q42, %l54 : i64
          %b56 = arith.andi %bok6_, %b55 : i1
          scf.yield %q42, %w44#0, %b56 : i64, i64, i1
        }
        scf.yield %w39#2 : i1
      } else {
        scf.yield %false : i1
      }
      %s57 = arith.select %i19, %c0, %c1 : i64
      %v58 = arith.addi %a8, %s57 : i64
      scf.yield %v58 : i64
    }
    %g59 = llvm.mlir.addressof @ut_name_gb : !llvm.ptr
    %r60 = func.call @ucdt_report(%g59, %n2, %f7#0) : (!llvm.ptr, i64, i64) -> i64
    return %r60 : i64
  }

  // WordBreakTest-18.0.0 (all cases): wb_next from the start and wb_prev
  // from the end stop exactly at the expected boundaries.
  func.func @test_segment_word_conformance() -> i64 attributes {test.cases = "base", test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %c256 = arith.constant 256 : i64
    %true = arith.constant true
    %false = arith.constant false
    %cbuf = arith.constant 1024 : i64
    %cpos = arith.constant 257 : i64
    %buf = llvm.alloca %cbuf x i8 : (i64) -> !llvm.ptr
    %pos = llvm.alloca %cpos x i64 : (i64) -> !llvm.ptr
    %g1 = llvm.mlir.addressof @ucdt_wb_count : !llvm.ptr
    %n2 = llvm.load %g1 : !llvm.ptr -> i64
    %g3 = llvm.mlir.addressof @ucdt_wb_off : !llvm.ptr
    %g4 = llvm.mlir.addressof @ucdt_wb_cp : !llvm.ptr
    %g5 = llvm.mlir.addressof @ucdt_wb_brk : !llvm.ptr
    %f7:1 = scf.for %k6 = %c0 to %n2 step %c1 iter_args(%a8 = %c0) -> (i64) : i64 {
      %q9 = llvm.getelementptr %g3[%k6] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      %l10 = llvm.load %q9 : !llvm.ptr -> i32
      %e11 = arith.extsi %l10 : i32 to i64
      %v12 = arith.addi %k6, %c1 : i64
      %q13 = llvm.getelementptr %g3[%v12] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      %l14 = llvm.load %q13 : !llvm.ptr -> i32
      %e15 = arith.extsi %l14 : i32 to i64
      %v16 = arith.subi %e15, %e11 : i64
      %v17 = arith.addi %e11, %k6 : i64
      %b18 = arith.cmpi sle, %v16, %c256 : i64
      %i19 = scf.if %b18 -> (i1) {
        %len20 = func.call @ucdt_encode(%g4, %e11, %v16, %buf, %pos) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
        // Forward: every wb_next from 0 lands on the next expected boundary.
        %w21:3 = scf.while (%fpk6 = %c0, %fkk6 = %c0, %fok6 = %true) : (i64, i64, i1) -> (i64, i64, i1) {
          %b22 = arith.cmpi slt, %fpk6, %len20 : i64
          %b23 = arith.andi %fok6, %b22 : i1
          scf.condition(%b23) %fpk6, %fkk6, %fok6 : i64, i64, i1
        } do {
        ^bb0(%fpk6_: i64, %fkk6_: i64, %fok6_: i1):
          %q24 = func.call @wb_next(%buf, %len20, %fpk6_) : (!llvm.ptr, i64, i64) -> i64
          %v25 = arith.addi %fkk6_, %c1 : i64
          %w26:1 = scf.while (%fjk6 = %v25) : (i64) -> (i64) {
            %b27 = arith.cmpi slt, %fjk6, %v16 : i64
            %i28 = scf.if %b27 -> (i1) {
              %v29 = arith.addi %v17, %fjk6 : i64
              %q30 = llvm.getelementptr %g5[%v29] : (!llvm.ptr, i64) -> !llvm.ptr, i8
              %l31 = llvm.load %q30 : !llvm.ptr -> i8
              %e32 = arith.extsi %l31 : i8 to i64
              %b33 = arith.cmpi eq, %e32, %c0 : i64
              scf.yield %b33 : i1
            } else {
              scf.yield %false : i1
            }
            scf.condition(%i28) %fjk6 : i64
          } do {
          ^bb0(%fjk6_: i64):
            %v34 = arith.addi %fjk6_, %c1 : i64
            scf.yield %v34 : i64
          }
          %q35 = llvm.getelementptr %pos[%w26#0] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %l36 = llvm.load %q35 : !llvm.ptr -> i64
          %b37 = arith.cmpi eq, %q24, %l36 : i64
          %b38 = arith.andi %fok6_, %b37 : i1
          scf.yield %q24, %w26#0, %b38 : i64, i64, i1
        }
        // Backward: every wb_prev from the end lands on the previous one.
        %w39:3 = scf.while (%bpk6 = %len20, %bkk6 = %v16, %bok6 = %w21#2) : (i64, i64, i1) -> (i64, i64, i1) {
          %b40 = arith.cmpi sgt, %bpk6, %c0 : i64
          %b41 = arith.andi %bok6, %b40 : i1
          scf.condition(%b41) %bpk6, %bkk6, %bok6 : i64, i64, i1
        } do {
        ^bb0(%bpk6_: i64, %bkk6_: i64, %bok6_: i1):
          %q42 = func.call @wb_prev(%buf, %len20, %bpk6_) : (!llvm.ptr, i64, i64) -> i64
          %v43 = arith.subi %bkk6_, %c1 : i64
          %w44:1 = scf.while (%bjk6 = %v43) : (i64) -> (i64) {
            %b45 = arith.cmpi sgt, %bjk6, %c0 : i64
            %i46 = scf.if %b45 -> (i1) {
              %v47 = arith.addi %v17, %bjk6 : i64
              %q48 = llvm.getelementptr %g5[%v47] : (!llvm.ptr, i64) -> !llvm.ptr, i8
              %l49 = llvm.load %q48 : !llvm.ptr -> i8
              %e50 = arith.extsi %l49 : i8 to i64
              %b51 = arith.cmpi eq, %e50, %c0 : i64
              scf.yield %b51 : i1
            } else {
              scf.yield %false : i1
            }
            scf.condition(%i46) %bjk6 : i64
          } do {
          ^bb0(%bjk6_: i64):
            %v52 = arith.subi %bjk6_, %c1 : i64
            scf.yield %v52 : i64
          }
          %q53 = llvm.getelementptr %pos[%w44#0] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %l54 = llvm.load %q53 : !llvm.ptr -> i64
          %b55 = arith.cmpi eq, %q42, %l54 : i64
          %b56 = arith.andi %bok6_, %b55 : i1
          scf.yield %q42, %w44#0, %b56 : i64, i64, i1
        }
        scf.yield %w39#2 : i1
      } else {
        scf.yield %false : i1
      }
      %s57 = arith.select %i19, %c0, %c1 : i64
      %v58 = arith.addi %a8, %s57 : i64
      scf.yield %v58 : i64
    }
    %g59 = llvm.mlir.addressof @ut_name_wb : !llvm.ptr
    %r60 = func.call @ucdt_report(%g59, %n2, %f7#0) : (!llvm.ptr, i64, i64) -> i64
    return %r60 : i64
  }
}
