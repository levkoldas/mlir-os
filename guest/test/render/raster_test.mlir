// render/raster: setup of the triangle (0,0) (4,0) (0,4) — determinant of
// the half-pixel homogeneous vertex matrix, the transposed edge lanes (A
// of edge 1, its length word, the padding lane) — and the coverage of
// pixels inside, on the hypotenuse and outside, for both windings; a
// degenerate triangle has determinant 0.  Returns 0 or the number of the
// first failed check.
module {
  func.func private @rast_tri_setup(!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
  func.func private @rast_tri_coverage(!llvm.ptr, i64, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64

  func.func @test_raster_triangle() -> i64 attributes {test.pure} {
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
    %c11 = arith.constant 11 : i64
    %c64 = arith.constant 64 : i64
    %c128 = arith.constant 128 : i64
    %c255 = arith.constant 255 : i64
    %c2896 = arith.constant 2896 : i64
    %cm1 = arith.constant -1 : i64
    %cm8 = arith.constant -8 : i64
    %cm64 = arith.constant -64 : i64
    %e = llvm.alloca %c1 x !llvm.array<16 x i64> {alignment = 32 : i64} : (i64) -> !llvm.ptr
    %det = func.call @rast_tri_setup(%e, %c0, %c0, %c4, %c0, %c0, %c4) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
    // Edge 1 is (4,0)-(0,4): (A, B, C) = (8, 0, 1) x (0, 8, 1) = (-8, -8, 64),
    // |(A, B)| * 256 = isqrt(128 << 16) = 2896.
    %a1 = layout.load %e, @tri_edges::@a[%c1] : !llvm.ptr -> i64
    %l1 = layout.load %e, @tri_edges::@len[%c1] : !llvm.ptr -> i64
    %pc = layout.load %e, @tri_edges::@c[%c3] : !llvm.ptr -> i64
    %in = func.call @rast_tri_coverage(%e, %c1, %c1) : (!llvm.ptr, i64, i64) -> i64
    %on = func.call @rast_tri_coverage(%e, %c1, %c2) : (!llvm.ptr, i64, i64) -> i64
    %out = func.call @rast_tri_coverage(%e, %cm1, %c0) : (!llvm.ptr, i64, i64) -> i64
    %e1 = func.call @t_expect_eq(%c0, %det, %c64, %c1) : (i64, i64, i64, i64) -> i64
    %e2 = func.call @t_expect_eq(%e1, %a1, %cm8, %c2) : (i64, i64, i64, i64) -> i64
    %e3 = func.call @t_expect_eq(%e2, %l1, %c2896, %c3) : (i64, i64, i64, i64) -> i64
    %e4 = func.call @t_expect_eq(%e3, %pc, %c1, %c4) : (i64, i64, i64, i64) -> i64
    %e5 = func.call @t_expect_eq(%e4, %in, %c255, %c5) : (i64, i64, i64, i64) -> i64
    // Pixel (1, 2) has its centre (3, 5) half-pixels on the hypotenuse.
    %e6 = func.call @t_expect_eq(%e5, %on, %c128, %c6) : (i64, i64, i64, i64) -> i64
    %e7 = func.call @t_expect_eq(%e6, %out, %c0, %c7) : (i64, i64, i64, i64) -> i64
    // The opposite winding: negative determinant, same coverage.
    %rdet = func.call @rast_tri_setup(%e, %c0, %c0, %c0, %c4, %c4, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
    %ron = func.call @rast_tri_coverage(%e, %c1, %c2) : (!llvm.ptr, i64, i64) -> i64
    %rin = func.call @rast_tri_coverage(%e, %c1, %c1) : (!llvm.ptr, i64, i64) -> i64
    %e8 = func.call @t_expect_eq(%e7, %rdet, %cm64, %c8) : (i64, i64, i64, i64) -> i64
    %e9 = func.call @t_expect_eq(%e8, %ron, %c128, %c9) : (i64, i64, i64, i64) -> i64
    %e10 = func.call @t_expect_eq(%e9, %rin, %c255, %c10) : (i64, i64, i64, i64) -> i64
    // Collinear vertices.
    %flat = func.call @rast_tri_setup(%e, %c0, %c0, %c2, %c2, %c4, %c4) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
    %e11 = func.call @t_expect_eq(%e10, %flat, %c0, %c11) : (i64, i64, i64, i64) -> i64
    return %e11 : i64
  }
}
