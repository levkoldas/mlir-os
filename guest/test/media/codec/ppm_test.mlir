// media/codec/ppm: ppm_info and ppm_decode on P6 and P5 images (comments,
// maxval below 255, 16-bit samples), and rejection of truncated data,
// oversized numbers, ASCII formats, a missing separator, maxval 0 and a
// too-small output.  Returns 0 or the number of the first failed check.
module {
  llvm.func @ppm_info(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @ppm_decode(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  func.func private @t_memeq(!llvm.ptr, !llvm.ptr, i64) -> i1

  // 2x2 P6: red, green, blue, white.
  llvm.mlir.global internal constant @ppm_p6("P6\0A2 2\0A255\0A\FF\00\00\00\FF\00\00\00\FF\FF\FF\FF") : !llvm.array<23 x i8>
  llvm.mlir.global internal constant @ppm_p6_want(dense<[-65536, -16711936, -16776961, -1]> : tensor<4xi32>) : !llvm.array<4 x i32>
  // 3x1 P5 with comments and maxval 15: 0, 15, 8.
  llvm.mlir.global internal constant @ppm_p5("P5 # gray\0A3 1\0A# max\0A15\0A\00\0F\08") : !llvm.array<26 x i8>
  llvm.mlir.global internal constant @ppm_p5_want(dense<[-16777216, -1, -7829368]> : tensor<3xi32>) : !llvm.array<3 x i32>
  // 1x1 P6 with 16-bit samples, maxval 1000: 1000, 500, 0.
  llvm.mlir.global internal constant @ppm_p6w("P6\0A1 1\0A1000\0A\03\E8\01\F4\00\00") : !llvm.array<18 x i8>
  llvm.mlir.global internal constant @ppm_p6w_want(dense<[-32768]> : tensor<1xi32>) : !llvm.array<1 x i32>
  // Pixel data cut short.
  llvm.mlir.global internal constant @ppm_short("P6\0A2 2 255\0A\FF\00\00") : !llvm.array<14 x i8>
  // A 10-digit width.
  llvm.mlir.global internal constant @ppm_bigdim("P6\0A4294967296 2 255\0A") : !llvm.array<20 x i8>
  // Ascii p3 is not supported.
  llvm.mlir.global internal constant @ppm_p3("P3\0A1 1 255\0A1 2 3\0A") : !llvm.array<17 x i8>
  // No whitespace byte after maxval.
  llvm.mlir.global internal constant @ppm_nosep("P5\0A1 1 255") : !llvm.array<10 x i8>
  // Maxval 0.
  llvm.mlir.global internal constant @ppm_max0("P5\0A1 1 0\0A\00") : !llvm.array<10 x i8>

  func.func @test_ppm() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %cm1 = arith.constant -1 : i64
    %out = llvm.alloca %c1 x !llvm.array<4 x i32> : (i64) -> !llvm.ptr
    %ppm_p6 = llvm.mlir.addressof @ppm_p6 : !llvm.ptr
    %ppm_p6_l = arith.constant 23 : i64
    %ppm_p6_r = llvm.call @ppm_decode(%ppm_p6, %ppm_p6_l, %out, %c4) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %ppm_p6_n = arith.constant 4 : i64
    %ppm_p6_k = arith.constant 1 : i64
    %a1 = func.call @t_expect_eq(%c0, %ppm_p6_r, %ppm_p6_n, %ppm_p6_k) : (i64, i64, i64, i64) -> i64
    %ppm_p6_w = llvm.mlir.addressof @ppm_p6_want : !llvm.ptr
    %ppm_p6_b = arith.constant 16 : i64
    %ppm_p6_s = func.call @t_memeq(%out, %ppm_p6_w, %ppm_p6_b) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %ppm_p6_k1 = arith.constant 2 : i64
    %a2 = func.call @t_expect(%a1, %ppm_p6_s, %ppm_p6_k1) : (i64, i1, i64) -> i64
    %ppm_p5 = llvm.mlir.addressof @ppm_p5 : !llvm.ptr
    %ppm_p5_l = arith.constant 26 : i64
    %ppm_p5_r = llvm.call @ppm_decode(%ppm_p5, %ppm_p5_l, %out, %c4) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %ppm_p5_n = arith.constant 3 : i64
    %ppm_p5_k = arith.constant 3 : i64
    %a3 = func.call @t_expect_eq(%a2, %ppm_p5_r, %ppm_p5_n, %ppm_p5_k) : (i64, i64, i64, i64) -> i64
    %ppm_p5_w = llvm.mlir.addressof @ppm_p5_want : !llvm.ptr
    %ppm_p5_b = arith.constant 12 : i64
    %ppm_p5_s = func.call @t_memeq(%out, %ppm_p5_w, %ppm_p5_b) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %ppm_p5_k1 = arith.constant 4 : i64
    %a4 = func.call @t_expect(%a3, %ppm_p5_s, %ppm_p5_k1) : (i64, i1, i64) -> i64
    %ppm_p6w = llvm.mlir.addressof @ppm_p6w : !llvm.ptr
    %ppm_p6w_l = arith.constant 18 : i64
    %ppm_p6w_r = llvm.call @ppm_decode(%ppm_p6w, %ppm_p6w_l, %out, %c4) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %ppm_p6w_n = arith.constant 1 : i64
    %ppm_p6w_k = arith.constant 5 : i64
    %a5 = func.call @t_expect_eq(%a4, %ppm_p6w_r, %ppm_p6w_n, %ppm_p6w_k) : (i64, i64, i64, i64) -> i64
    %ppm_p6w_w = llvm.mlir.addressof @ppm_p6w_want : !llvm.ptr
    %ppm_p6w_b = arith.constant 4 : i64
    %ppm_p6w_s = func.call @t_memeq(%out, %ppm_p6w_w, %ppm_p6w_b) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %ppm_p6w_k1 = arith.constant 6 : i64
    %a6 = func.call @t_expect(%a5, %ppm_p6w_s, %ppm_p6w_k1) : (i64, i1, i64) -> i64
    %ppm_short = llvm.mlir.addressof @ppm_short : !llvm.ptr
    %ppm_short_l = arith.constant 14 : i64
    %ppm_short_r = llvm.call @ppm_decode(%ppm_short, %ppm_short_l, %out, %c4) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %ppm_short_k = arith.constant 7 : i64
    %a7 = func.call @t_expect_eq(%a6, %ppm_short_r, %cm1, %ppm_short_k) : (i64, i64, i64, i64) -> i64
    %ppm_bigdim = llvm.mlir.addressof @ppm_bigdim : !llvm.ptr
    %ppm_bigdim_l = arith.constant 20 : i64
    %ppm_bigdim_r = llvm.call @ppm_decode(%ppm_bigdim, %ppm_bigdim_l, %out, %c4) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %ppm_bigdim_k = arith.constant 8 : i64
    %a8 = func.call @t_expect_eq(%a7, %ppm_bigdim_r, %cm1, %ppm_bigdim_k) : (i64, i64, i64, i64) -> i64
    %ppm_p3 = llvm.mlir.addressof @ppm_p3 : !llvm.ptr
    %ppm_p3_l = arith.constant 17 : i64
    %ppm_p3_r = llvm.call @ppm_decode(%ppm_p3, %ppm_p3_l, %out, %c4) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %ppm_p3_k = arith.constant 9 : i64
    %a9 = func.call @t_expect_eq(%a8, %ppm_p3_r, %cm1, %ppm_p3_k) : (i64, i64, i64, i64) -> i64
    %ppm_nosep = llvm.mlir.addressof @ppm_nosep : !llvm.ptr
    %ppm_nosep_l = arith.constant 10 : i64
    %ppm_nosep_r = llvm.call @ppm_decode(%ppm_nosep, %ppm_nosep_l, %out, %c4) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %ppm_nosep_k = arith.constant 10 : i64
    %a10 = func.call @t_expect_eq(%a9, %ppm_nosep_r, %cm1, %ppm_nosep_k) : (i64, i64, i64, i64) -> i64
    %ppm_max0 = llvm.mlir.addressof @ppm_max0 : !llvm.ptr
    %ppm_max0_l = arith.constant 10 : i64
    %ppm_max0_r = llvm.call @ppm_decode(%ppm_max0, %ppm_max0_l, %out, %c4) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %ppm_max0_k = arith.constant 11 : i64
    %a11 = func.call @t_expect_eq(%a10, %ppm_max0_r, %cm1, %ppm_max0_k) : (i64, i64, i64, i64) -> i64
    // Room for 3 of the P6 image's 4 pixels.
    %c3 = arith.constant 3 : i64
    %small = llvm.call @ppm_decode(%ppm_p6, %ppm_p6_l, %out, %c3) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %ks = arith.constant 12 : i64
    %b0 = func.call @t_expect_eq(%a11, %small, %cm1, %ks) : (i64, i64, i64, i64) -> i64
    // ppm_info of the P5 image: 3 x 1, maxval 15, 1 channel, data at 23.
    %info = llvm.alloca %c1 x !llvm.array<5 x i64> : (i64) -> !llvm.ptr
    %ri = llvm.call @ppm_info(%ppm_p5, %ppm_p5_l, %info) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %ki = arith.constant 13 : i64
    %b1 = func.call @t_expect_eq(%b0, %ri, %c0, %ki) : (i64, i64, i64, i64) -> i64
    %p2 = llvm.getelementptr %info[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %mv = llvm.load %p2 : !llvm.ptr -> i64
    %c15 = arith.constant 15 : i64
    %b2 = func.call @t_expect_eq(%b1, %mv, %c15, %ki) : (i64, i64, i64, i64) -> i64
    %p4 = llvm.getelementptr %info[4] : (!llvm.ptr) -> !llvm.ptr, i64
    %off = llvm.load %p4 : !llvm.ptr -> i64
    %woff = arith.constant 23 : i64
    %b3 = func.call @t_expect_eq(%b2, %off, %woff, %ki) : (i64, i64, i64, i64) -> i64
    return %b3 : i64
  }
}
