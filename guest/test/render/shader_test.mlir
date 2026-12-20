// render/shader: the pixel-centre mapping of a destination rectangle onto
// a source image — 2 texels over 4 pixels (u = -1/4 clamped, 1/4, 3/4,
// 5/4 clamped) and 4 texels over 2 pixels at x = 10 (u = 1/2, 5/2), in
// 24.8 fixed point; v of a one-row image is 0.  Returns 0 or the number
// of the first failed check.
module {
  func.func private @sh_affine_rect(!llvm.ptr, i64, i64, i64, i64, i64, i64)
  func.func private @sh_affine_map(!llvm.ptr, i64, i64) -> (i64, i64)
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64

  func.func @test_shader_affine() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %c64 = arith.constant 64 : i64
    %c128 = arith.constant 128 : i64
    %c192 = arith.constant 192 : i64
    %c256 = arith.constant 256 : i64
    %c640 = arith.constant 640 : i64
    %m = llvm.alloca %c1 x !llvm.array<8 x i64> : (i64) -> !llvm.ptr
    func.call @sh_affine_rect(%m, %c0, %c5, %c4, %c1, %c2, %c1) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> ()
    %p0:2 = func.call @sh_affine_map(%m, %c0, %c5) : (!llvm.ptr, i64, i64) -> (i64, i64)
    %p1:2 = func.call @sh_affine_map(%m, %c1, %c5) : (!llvm.ptr, i64, i64) -> (i64, i64)
    %p2:2 = func.call @sh_affine_map(%m, %c2, %c5) : (!llvm.ptr, i64, i64) -> (i64, i64)
    %p3:2 = func.call @sh_affine_map(%m, %c3, %c5) : (!llvm.ptr, i64, i64) -> (i64, i64)
    %e1 = func.call @t_expect_eq(%c0, %p0#0, %c0, %c1) : (i64, i64, i64, i64) -> i64
    %e2 = func.call @t_expect_eq(%e1, %p1#0, %c64, %c2) : (i64, i64, i64, i64) -> i64
    %e3 = func.call @t_expect_eq(%e2, %p2#0, %c192, %c3) : (i64, i64, i64, i64) -> i64
    %e4 = func.call @t_expect_eq(%e3, %p3#0, %c256, %c4) : (i64, i64, i64, i64) -> i64
    %e5 = func.call @t_expect_eq(%e4, %p1#1, %c0, %c5) : (i64, i64, i64, i64) -> i64
    func.call @sh_affine_rect(%m, %c10, %c0, %c2, %c2, %c4, %c4) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> ()
    %q0:2 = func.call @sh_affine_map(%m, %c10, %c0) : (!llvm.ptr, i64, i64) -> (i64, i64)
    %q1:2 = func.call @sh_affine_map(%m, %c11, %c1) : (!llvm.ptr, i64, i64) -> (i64, i64)
    %e6 = func.call @t_expect_eq(%e5, %q0#0, %c128, %c6) : (i64, i64, i64, i64) -> i64
    %e7 = func.call @t_expect_eq(%e6, %q1#1, %c640, %c7) : (i64, i64, i64, i64) -> i64
    return %e7 : i64
  }
}
