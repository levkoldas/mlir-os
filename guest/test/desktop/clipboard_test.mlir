// System clipboard (desktop/clipboard.mlir).
//   test_clipboard   a set replaces the selection, a get copies it whole or
//                    refuses a short buffer, an empty set clears it, and
//                    a negative or oversized length is refused with the
//                    selection kept.
// Returns 0 or the number of the first failed check.
module {
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  func.func private @t_memeq(!llvm.ptr, !llvm.ptr, i64) -> i1
  llvm.func @clip_set(!llvm.ptr, i64) -> i64
  llvm.func @clip_get(!llvm.ptr, i64) -> i64
  llvm.func @clip_len() -> i64
  llvm.mlir.global internal constant @s_abc("abc")
  llvm.mlir.global internal constant @s_xy("xy")

  func.func @test_clipboard() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %m1 = arith.constant -1 : i64
    %einval = arith.constant -22 : i64
    %e2big = arith.constant -7 : i64
    %enodata = arith.constant -61 : i64
    %emsgsize = arith.constant -90 : i64
    %max = layout.constant @CLIP_MAX
    %over = arith.addi %max, %c1 : i64
    %buf = llvm.alloca %c8 x i8 : (i64) -> !llvm.ptr
    %abc = llvm.mlir.addressof @s_abc : !llvm.ptr
    %xy = llvm.mlir.addressof @s_xy : !llvm.ptr
    %s0 = llvm.call @clip_set(%abc, %c3) : (!llvm.ptr, i64) -> i64
    %e1 = func.call @t_expect_eq(%c0, %s0, %c0, %c1) : (i64, i64, i64, i64) -> i64
    %n0 = llvm.call @clip_len() : () -> i64
    %e2 = func.call @t_expect_eq(%e1, %n0, %c3, %c2) : (i64, i64, i64, i64) -> i64
    %g0 = llvm.call @clip_get(%buf, %c2) : (!llvm.ptr, i64) -> i64
    %e3 = func.call @t_expect_eq(%e2, %g0, %emsgsize, %c3) : (i64, i64, i64, i64) -> i64
    %g1 = llvm.call @clip_get(%buf, %c8) : (!llvm.ptr, i64) -> i64
    %m = func.call @t_memeq(%buf, %abc, %c3) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %e4 = func.call @t_expect_eq(%e3, %g1, %c3, %c4) : (i64, i64, i64, i64) -> i64
    %e5 = func.call @t_expect(%e4, %m, %c5) : (i64, i1, i64) -> i64
    // A new selection replaces it; bad lengths keep it.
    %s1 = llvm.call @clip_set(%xy, %c2) : (!llvm.ptr, i64) -> i64
    %b0 = llvm.call @clip_set(%abc, %m1) : (!llvm.ptr, i64) -> i64
    %b1 = llvm.call @clip_set(%abc, %over) : (!llvm.ptr, i64) -> i64
    %e6 = func.call @t_expect_eq(%e5, %b0, %einval, %c6) : (i64, i64, i64, i64) -> i64
    %e7 = func.call @t_expect_eq(%e6, %b1, %e2big, %c7) : (i64, i64, i64, i64) -> i64
    %g2 = llvm.call @clip_get(%buf, %c8) : (!llvm.ptr, i64) -> i64
    %m2 = func.call @t_memeq(%buf, %xy, %c2) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %ok2 = arith.cmpi eq, %g2, %c2 : i64
    %k2 = arith.andi %ok2, %m2 : i1
    %e8 = func.call @t_expect(%e7, %k2, %c8) : (i64, i1, i64) -> i64
    // An empty set clears it.
    %s2 = llvm.call @clip_set(%xy, %c0) : (!llvm.ptr, i64) -> i64
    %n1 = llvm.call @clip_len() : () -> i64
    %g3 = llvm.call @clip_get(%buf, %c8) : (!llvm.ptr, i64) -> i64
    %e9 = func.call @t_expect_eq(%e8, %n1, %c0, %c9) : (i64, i64, i64, i64) -> i64
    %e10 = func.call @t_expect_eq(%e9, %g3, %enodata, %c10) : (i64, i64, i64, i64) -> i64
    return %e10 : i64
  }
}
