// render/texsample: bilinear sampling exactly at and clamped beyond the
// four texel centres of a 2x2 texture, filtering between texels, an empty
// texture, and a 4x4 -> 2x2 mipmap level.
// Returns 0 or the number of the first failed check.
module {
  llvm.func @tex_bilinear(!llvm.ptr, i64, i64, i64, i64) -> i64
  llvm.func @tex_mipmap(!llvm.ptr, !llvm.ptr, i64, i64) -> i64
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  func.func private @t_memeq(!llvm.ptr, !llvm.ptr, i64) -> i1

  // Red, green / blue, white.
  llvm.mlir.global internal constant @tex_data(dense<[16711680, 65280, 255, -1]> : tensor<4xi32>) {alignment = 16 : i64} : !llvm.array<4 x i32>
  llvm.mlir.global internal constant @tex_lin(dense<[0, 13158600, 6579300, 16777215]> : tensor<4xi32>) {alignment = 16 : i64} : !llvm.array<4 x i32>
  llvm.mlir.global internal constant @tex_mip_src(dense<[0, 4194304, 8388608, 16711680, 2097152, 6291456, 10485760, 14614528, 1048576, 5242880, 9437184, 13565952, 3145728, 7340032, 11534336, 15663104]> : tensor<16xi32>) {alignment = 64 : i64} : !llvm.array<16 x i32>
  llvm.mlir.global internal constant @tex_mip_expect(dense<[3145728, 12582912, 4194304, 12582912]> : tensor<4xi32>) {alignment = 16 : i64} : !llvm.array<4 x i32>

  func.func @test_texsample_tex() -> i64 attributes {test.pure} {
    %one = arith.constant 1 : i32
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c128 = arith.constant 128 : i64
    %c255 = arith.constant 255 : i64
    %red = arith.constant 16711680 : i64
    %green = arith.constant 65280 : i64
    %white = arith.constant 4294967295 : i64
    %lin_a = arith.constant 6579300 : i64
    %lin_b = arith.constant 14935011 : i64
    %data = llvm.mlir.addressof @tex_data : !llvm.ptr
    %lin = llvm.mlir.addressof @tex_lin : !llvm.ptr
    %src = llvm.mlir.addressof @tex_mip_src : !llvm.ptr
    %want = llvm.mlir.addressof @tex_mip_expect : !llvm.ptr
    %c256 = arith.constant 256 : i64
    %cm100 = arith.constant -100 : i64
    %c1000 = arith.constant 1000 : i64
    %cm1 = arith.constant -1 : i64
    %n00 = llvm.call @tex_bilinear(%data, %c2, %c2, %cm100, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %n10 = llvm.call @tex_bilinear(%data, %c2, %c2, %c256, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %n01 = llvm.call @tex_bilinear(%data, %c2, %c2, %c0, %c256) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %n11 = llvm.call @tex_bilinear(%data, %c2, %c2, %c1000, %c1000) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %empty = llvm.call @tex_bilinear(%data, %c0, %c2, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %b1 = llvm.call @tex_bilinear(%lin, %c2, %c2, %c128, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %b2 = llvm.call @tex_bilinear(%lin, %c2, %c2, %c255, %c128) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %mip = llvm.alloca %one x !llvm.array<4 x i32> {alignment = 16 : i64} : (i32) -> !llvm.ptr
    %m = llvm.call @tex_mipmap(%src, %mip, %c4, %c4) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %same = func.call @t_memeq(%want, %mip, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %e1 = func.call @t_expect_eq(%c0, %n00, %red, %c1) : (i64, i64, i64, i64) -> i64
    %e2 = func.call @t_expect_eq(%e1, %n10, %green, %c2) : (i64, i64, i64, i64) -> i64
    %e3 = func.call @t_expect_eq(%e2, %n01, %c255, %c3) : (i64, i64, i64, i64) -> i64
    %e4 = func.call @t_expect_eq(%e3, %n11, %white, %c4) : (i64, i64, i64, i64) -> i64
    %e5 = func.call @t_expect_eq(%e4, %b1, %lin_a, %c5) : (i64, i64, i64, i64) -> i64
    %e6 = func.call @t_expect_eq(%e5, %b2, %lin_b, %c6) : (i64, i64, i64, i64) -> i64
    %e7 = func.call @t_expect_eq(%e6, %m, %c4, %c7) : (i64, i64, i64, i64) -> i64
    %e8 = func.call @t_expect(%e7, %same, %c8) : (i64, i1, i64) -> i64
    %c9 = arith.constant 9 : i64
    %e9 = func.call @t_expect_eq(%e8, %empty, %cm1, %c9) : (i64, i64, i64, i64) -> i64
    return %e9 : i64
  }
}
