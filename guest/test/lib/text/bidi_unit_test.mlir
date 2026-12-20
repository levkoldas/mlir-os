// bidi_levels argument errors and the empty paragraph; L2 at one level.
module {
  func.func private @bidi_levels(!llvm.ptr, i64, i64, !llvm.ptr) -> i64
  func.func private @bidi_line(!llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64

  // bidi_levels rejects a direction other than -1, 0, 1 and a negative
  // length with -EINVAL; an empty paragraph has the requested level (0 for
  // auto); an RTL paragraph of "abc" resolves to level 2 and bidi_line reverses
  // nothing at the single level.
  func.func @test_bidi_errors() -> i64 attributes {test.pure} {
    %c4 = arith.constant 4 : i64
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %cm22 = arith.constant -22 : i64
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %c3 = arith.constant 3 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c9 = arith.constant 9 : i64
    %c7 = arith.constant 7 : i64
    %c10 = arith.constant 10 : i64
    %c8 = arith.constant 8 : i64
    %c11 = arith.constant 11 : i64
    %cps = llvm.alloca %c4 x i32 : (i64) -> !llvm.ptr
    %lev = llvm.alloca %c4 x i8 : (i64) -> !llvm.ptr
    %map = llvm.alloca %c4 x i32 : (i64) -> !llvm.ptr
    %r1 = func.call @bidi_levels(%cps, %c0, %c2, %lev) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %acc2 = func.call @t_expect_eq(%c0, %r1, %cm22, %c1) : (i64, i64, i64, i64) -> i64
    %r3 = func.call @bidi_levels(%cps, %cm1, %c0, %lev) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %acc4 = func.call @t_expect_eq(%acc2, %r3, %cm22, %c2) : (i64, i64, i64, i64) -> i64
    %r5 = func.call @bidi_levels(%cps, %c0, %c1, %lev) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %acc6 = func.call @t_expect_eq(%acc4, %r5, %c1, %c3) : (i64, i64, i64, i64) -> i64
    %r7 = func.call @bidi_levels(%cps, %c0, %cm1, %lev) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %acc8 = func.call @t_expect_eq(%acc6, %r7, %c0, %c4) : (i64, i64, i64, i64) -> i64
    %q9 = llvm.getelementptr %cps[0] : (!llvm.ptr) -> !llvm.ptr, i32
    %v10 = arith.constant 97 : i32
    llvm.store %v10, %q9 : i32, !llvm.ptr
    %q11 = llvm.getelementptr %cps[1] : (!llvm.ptr) -> !llvm.ptr, i32
    %v12 = arith.constant 98 : i32
    llvm.store %v12, %q11 : i32, !llvm.ptr
    %q13 = llvm.getelementptr %cps[2] : (!llvm.ptr) -> !llvm.ptr, i32
    %v14 = arith.constant 99 : i32
    llvm.store %v14, %q13 : i32, !llvm.ptr
    %r15 = func.call @bidi_levels(%cps, %c3, %c1, %lev) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %acc16 = func.call @t_expect_eq(%acc8, %r15, %c1, %c5) : (i64, i64, i64, i64) -> i64
    %ln = func.call @bidi_line(%cps, %lev, %r15, %c0, %c3, %map) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    %q17 = llvm.getelementptr %lev[%c0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %l18 = llvm.load %q17 : !llvm.ptr -> i8
    %e19 = arith.extui %l18 : i8 to i64
    %acc20 = func.call @t_expect_eq(%acc16, %e19, %c2, %c6) : (i64, i64, i64, i64) -> i64
    %q21 = llvm.getelementptr %map[%c0] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %l22 = llvm.load %q21 : !llvm.ptr -> i32
    %e23 = arith.extui %l22 : i32 to i64
    %acc24 = func.call @t_expect_eq(%acc20, %e23, %c0, %c9) : (i64, i64, i64, i64) -> i64
    %q25 = llvm.getelementptr %lev[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %l26 = llvm.load %q25 : !llvm.ptr -> i8
    %e27 = arith.extui %l26 : i8 to i64
    %acc28 = func.call @t_expect_eq(%acc24, %e27, %c2, %c7) : (i64, i64, i64, i64) -> i64
    %q29 = llvm.getelementptr %map[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %l30 = llvm.load %q29 : !llvm.ptr -> i32
    %e31 = arith.extui %l30 : i32 to i64
    %acc32 = func.call @t_expect_eq(%acc28, %e31, %c1, %c10) : (i64, i64, i64, i64) -> i64
    %q33 = llvm.getelementptr %lev[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %l34 = llvm.load %q33 : !llvm.ptr -> i8
    %e35 = arith.extui %l34 : i8 to i64
    %acc36 = func.call @t_expect_eq(%acc32, %e35, %c2, %c8) : (i64, i64, i64, i64) -> i64
    %q37 = llvm.getelementptr %map[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %l38 = llvm.load %q37 : !llvm.ptr -> i32
    %e39 = arith.extui %l38 : i32 to i64
    %acc40 = func.call @t_expect_eq(%acc36, %e39, %c2, %c11) : (i64, i64, i64, i64) -> i64
    return %acc40 : i64
  }
}
