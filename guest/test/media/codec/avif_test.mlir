// media/codec/avif: ftyp box parsing.  Returns 0 or the number of the first
// failed check.
module {
  llvm.func @avif_parse_ftyp(!llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  func.func private @t_memeq(!llvm.ptr, !llvm.ptr, i64) -> i1

  // 24-byte ftyp: major 'avif', minor 0, compatible {'mif1', 'avif'}.
  llvm.mlir.global internal constant @av_image("\00\00\00\18ftypavif\00\00\00\00mif1avif")
  llvm.mlir.global internal constant @av_expect(dense<[1718187617, 0, 2, 1]> : tensor<4xi64>) : !llvm.array<4 x i64>
  // Same box with major brand 'avio'.
  llvm.mlir.global internal constant @av_avio("\00\00\00\18ftypavio\00\00\00\00mif1avif")

  func.func @test_avif() -> i64 attributes {test.pure} {
    %one = arith.constant 1 : i32
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c24 = arith.constant 24 : i64
    %c32 = arith.constant 32 : i64
    %b_avio = arith.constant 1869182561 : i64
    %out = llvm.alloca %one x !llvm.array<4 x i64> : (i32) -> !llvm.ptr
    %img = llvm.mlir.addressof @av_image : !llvm.ptr
    %want = llvm.mlir.addressof @av_expect : !llvm.ptr
    %r = llvm.call @avif_parse_ftyp(%img, %c24, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %a1 = func.call @t_expect_eq(%c0, %r, %c4, %c1) : (i64, i64, i64, i64) -> i64
    %same = func.call @t_memeq(%out, %want, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a2 = func.call @t_expect(%a1, %same, %c2) : (i64, i1, i64) -> i64
    %avio = llvm.mlir.addressof @av_avio : !llvm.ptr
    %r2 = llvm.call @avif_parse_ftyp(%avio, %c24, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %a3 = func.call @t_expect_eq(%a2, %r2, %c4, %c3) : (i64, i64, i64, i64) -> i64
    %major = llvm.load %out : !llvm.ptr -> i64
    %a4 = func.call @t_expect_eq(%a3, %major, %b_avio, %c4) : (i64, i64, i64, i64) -> i64
    return %a4 : i64
  }
}
