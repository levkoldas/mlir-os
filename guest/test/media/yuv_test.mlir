// media/yuv: BT.601 full-range Y'CbCr to R'G'B' with libjpeg rounding and
// clamping (ycc_to_rgb_row); the expected words come from Python's port of
// libjpeg's ycc_rgb_convert.  Five pixels in one row (a masked vector
// step); the word after them must stay untouched.  The exhaustive check
// against the scalar arithmetic is media/codec/jpegpar_test.mlir's
// test_jpegpar_ycc.  Returns 0 or the number of the first failed check.
module {
  // Y, Cb, Cr: white and black (neutral chroma), red (R 254, G and B clamp
  // at 0), mixed signs (both G products and the R/B rounding), brown.
  llvm.mlir.global internal constant @yv_y(dense<[255, 0, 76, 100, 30]> : tensor<5xi8>) : !llvm.array<5 x i8>
  llvm.mlir.global internal constant @yv_cb(dense<[128, 128, 84, -56, 90]> : tensor<5xi8>) : !llvm.array<5 x i8>
  llvm.mlir.global internal constant @yv_cr(dense<[128, 128, -1, 50, -116]> : tensor<5xi8>) : !llvm.array<5 x i8>
  llvm.mlir.global internal constant @yv_want(dense<[-1, -16777216, -131072, -16743452, -13688064, 1234]> : tensor<6xi32>) : !llvm.array<6 x i32>
  llvm.func @ycc_to_rgb_row(!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64)
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_memeq(!llvm.ptr, !llvm.ptr, i64) -> i1

  func.func @test_yuv() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c24 = arith.constant 24 : i64
    %guard = arith.constant 1234 : i32
    %y = llvm.mlir.addressof @yv_y : !llvm.ptr
    %cb = llvm.mlir.addressof @yv_cb : !llvm.ptr
    %cr = llvm.mlir.addressof @yv_cr : !llvm.ptr
    %want = llvm.mlir.addressof @yv_want : !llvm.ptr
    %out = llvm.alloca %c6 x i32 : (i64) -> !llvm.ptr
    %g = llvm.getelementptr %out[5] : (!llvm.ptr) -> !llvm.ptr, i32
    llvm.store %guard, %g : i32, !llvm.ptr
    llvm.call @ycc_to_rgb_row(%y, %cb, %cr, %out, %c5) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    %same = func.call @t_memeq(%out, %want, %c24) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a = func.call @t_expect(%c0, %same, %c1) : (i64, i1, i64) -> i64
    return %a : i64
  }
}
