// UAX #14 conformance: LineBreakTest of Unicode 18.0.0 in full (vectors
// from `r0-gen ucdtest`); prints the pass count.
module {
  llvm.mlir.global external constant @ucdt_lb_count() : i64
  llvm.mlir.global external constant @ucdt_lb_off() : !llvm.array<0 x i32>
  llvm.mlir.global external constant @ucdt_lb_cp() : !llvm.array<0 x i32>
  llvm.mlir.global external constant @ucdt_lb_brk() : !llvm.array<0 x i8>
  llvm.mlir.global internal constant @ut_name_lb("ucd LineBreakTest\00")
  func.func private @ucdt_encode(!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
  func.func private @ucdt_report(!llvm.ptr, i64, i64) -> i64
  func.func private @lb_breaks(!llvm.ptr, i64, !llvm.ptr) -> i64

  // LineBreakTest-18.0.0 (all cases): lb_breaks marks a break (1 or 2)
  // exactly where the test has one, nothing at offsets inside a code point,
  // and 2 at the end.
  func.func @test_linebreak_conformance() -> i64 attributes {test.cases = "base", test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c256 = arith.constant 256 : i64
    %false = arith.constant false
    %cbuf = arith.constant 1025 : i64
    %cpos = arith.constant 257 : i64
    %buf = llvm.alloca %cbuf x i8 : (i64) -> !llvm.ptr
    %out = llvm.alloca %cbuf x i8 : (i64) -> !llvm.ptr
    %pos = llvm.alloca %cpos x i64 : (i64) -> !llvm.ptr
    %g1 = llvm.mlir.addressof @ucdt_lb_count : !llvm.ptr
    %n2 = llvm.load %g1 : !llvm.ptr -> i64
    %g3 = llvm.mlir.addressof @ucdt_lb_off : !llvm.ptr
    %g4 = llvm.mlir.addressof @ucdt_lb_cp : !llvm.ptr
    %g5 = llvm.mlir.addressof @ucdt_lb_brk : !llvm.ptr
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
        %rc21 = func.call @lb_breaks(%buf, %len20, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
        // Walk the bytes: code point k starts at pos[k]; the test gives
        // no answer before the first one (sot, LB2: no break).
        %v22 = arith.addi %len20, %c1 : i64
        %b23 = arith.cmpi eq, %rc21, %c0 : i64
        %f25:2 = scf.for %k24 = %c0 to %v22 step %c1 iter_args(%a26 = %c0, %a27 = %b23) -> (i64, i1) : i64 {
          %q28 = llvm.getelementptr %pos[%a26] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %l29 = llvm.load %q28 : !llvm.ptr -> i64
          %b30 = arith.cmpi eq, %l29, %k24 : i64
          %q31 = llvm.getelementptr %out[%k24] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %l32 = llvm.load %q31 : !llvm.ptr -> i8
          %e33 = arith.extsi %l32 : i8 to i64
          %i34:2 = scf.if %b30 -> (i64, i1) {
            %v35 = arith.addi %v17, %a26 : i64
            %q36 = llvm.getelementptr %g5[%v35] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %l37 = llvm.load %q36 : !llvm.ptr -> i8
            %e38 = arith.extsi %l37 : i8 to i64
            %b39 = arith.cmpi eq, %a26, %c0 : i64
            %s40 = arith.select %b39, %c0, %e38 : i64
            %v41 = arith.addi %a26, %c1 : i64
            %b42 = arith.cmpi ne, %e33, %c0 : i64
            %b43 = arith.cmpi ne, %s40, %c0 : i64
            %b44 = arith.cmpi eq, %b42, %b43 : i1
            %b45 = arith.andi %a27, %b44 : i1
            scf.yield %v41, %b45 : i64, i1
          } else {
            %b46 = arith.cmpi eq, %e33, %c0 : i64
            %b47 = arith.andi %a27, %b46 : i1
            scf.yield %a26, %b47 : i64, i1
          }
          scf.yield %i34#0, %i34#1 : i64, i1
        }
        %q48 = llvm.getelementptr %out[%len20] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %l49 = llvm.load %q48 : !llvm.ptr -> i8
        %e50 = arith.extsi %l49 : i8 to i64
        %b51 = arith.cmpi eq, %e50, %c2 : i64
        %b52 = arith.andi %f25#1, %b51 : i1
        scf.yield %b52 : i1
      } else {
        scf.yield %false : i1
      }
      %s53 = arith.select %i19, %c0, %c1 : i64
      %v54 = arith.addi %a8, %s53 : i64
      scf.yield %v54 : i64
    }
    %g55 = llvm.mlir.addressof @ut_name_lb : !llvm.ptr
    %r56 = func.call @ucdt_report(%g55, %n2, %f7#0) : (!llvm.ptr, i64, i64) -> i64
    return %r56 : i64
  }
}
