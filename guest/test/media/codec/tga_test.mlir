// media/codec/tga: tga_info and tga_decode on true-colour (24-, 32- and
// 16-bit), colour-mapped and grayscale images, raw and run-length, every
// origin, and rejection of a too-small output, truncated data, an index
// outside the colour map and RLE packets past the image.  Returns 0 or the
// number of the first failed check.
module {
  llvm.func @tga_info(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @tga_decode(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  func.func private @t_memeq(!llvm.ptr, !llvm.ptr, i64) -> i1

  // 2x2 true-colour 24-bit, top-left origin: blue, green, red, white.
  llvm.mlir.global internal constant @tga_img("\00\00\02\00\00\00\00\00\00\00\00\00\02\00\02\00\18 \FF\00\00\00\FF\00\00\00\FF\FF\FF\FF") : !llvm.array<30 x i8>
  llvm.mlir.global internal constant @tga_img_want(dense<[-16776961, -16711936, -65536, -1]> : tensor<4xi32>) : !llvm.array<4 x i32>
  // 2x2 RLE 24-bit: two runs of two.
  llvm.mlir.global internal constant @tga_rle("\00\00\0A\00\00\00\00\00\00\00\00\00\02\00\02\00\18 \81\FF\00\00\81\FF\FF\FF") : !llvm.array<26 x i8>
  llvm.mlir.global internal constant @tga_rle_want(dense<[-16776961, -16776961, -1, -1]> : tensor<4xi32>) : !llvm.array<4 x i32>
  // the same pixels stored bottom-up.
  llvm.mlir.global internal constant @tga_bottomup("\00\00\02\00\00\00\00\00\00\00\00\00\02\00\02\00\18\00\FF\00\00\00\FF\00\00\00\FF\FF\FF\FF") : !llvm.array<30 x i8>
  llvm.mlir.global internal constant @tga_bottomup_want(dense<[-65536, -1, -16776961, -16711936]> : tensor<4xi32>) : !llvm.array<4 x i32>
  // stored bottom-up and right-to-left.
  llvm.mlir.global internal constant @tga_bottomright("\00\00\02\00\00\00\00\00\00\00\00\00\02\00\02\00\18\10\FF\00\00\00\FF\00\00\00\FF\FF\FF\FF") : !llvm.array<30 x i8>
  llvm.mlir.global internal constant @tga_bottomright_want(dense<[-1, -65536, -16711936, -16776961]> : tensor<4xi32>) : !llvm.array<4 x i32>
  // 2x1 colour-mapped, image ID, map entries 2..3.
  llvm.mlir.global internal constant @tga_cmap("\01\01\01\02\00\02\00\18\00\00\00\00\02\00\01\00\08 X\10 0@P`\03\02") : !llvm.array<27 x i8>
  llvm.mlir.global internal constant @tga_cmap_want(dense<[-10465216, -13623280]> : tensor<2xi32>) : !llvm.array<2 x i32>
  // 3x1 RLE grayscale: run of two 0x80, raw 0xFF.
  llvm.mlir.global internal constant @tga_gray("\00\00\0B\00\00\00\00\00\00\00\00\00\03\00\01\00\08 \81\80\00\FF") : !llvm.array<22 x i8>
  llvm.mlir.global internal constant @tga_gray_want(dense<[-8355712, -8355712, -1]> : tensor<3xi32>) : !llvm.array<3 x i32>
  // 2x1 32-bit with 8 attribute bits: alpha kept.
  llvm.mlir.global internal constant @tga_alpha("\00\00\02\00\00\00\00\00\00\00\00\00\02\00\01\00 (\01\02\03@\04\05\06\80") : !llvm.array<26 x i8>
  llvm.mlir.global internal constant @tga_alpha_want(dense<[1073938945, -2147089148]> : tensor<2xi32>) : !llvm.array<2 x i32>
  // 2x1 16-bit X1R5G5B5: red, blue (attribute bit set).
  llvm.mlir.global internal constant @tga_16("\00\00\02\00\00\00\00\00\00\00\00\00\02\00\01\00\10 \00|\1F\80") : !llvm.array<22 x i8>
  llvm.mlir.global internal constant @tga_16_want(dense<[-65536, -16776961]> : tensor<2xi32>) : !llvm.array<2 x i32>
  // Index 5 with a one-entry map.
  llvm.mlir.global internal constant @tga_badidx("\00\01\01\00\00\01\00\18\00\00\00\00\01\00\01\00\08 \01\02\03\05") : !llvm.array<22 x i8>
  // A run of 3 in a 2-pixel image.
  llvm.mlir.global internal constant @tga_over("\00\00\0A\00\00\00\00\00\00\00\00\00\02\00\01\00\18 \82\01\02\03") : !llvm.array<22 x i8>

  // Decodes `data` and compares with `want` (n pixels); codes base, base+1.
  func.func private @dec(%acc: i64, %data: !llvm.ptr, %len: i64, %want: !llvm.ptr, %n: i64, %base: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %out = llvm.alloca %c1 x !llvm.array<4 x i32> : (i64) -> !llvm.ptr
    %r = llvm.call @tga_decode(%data, %len, %out, %c4) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %a1 = func.call @t_expect_eq(%acc, %r, %n, %base) : (i64, i64, i64, i64) -> i64
    %bytes = arith.muli %n, %c4 : i64
    %same = func.call @t_memeq(%out, %want, %bytes) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %k = arith.addi %base, %c1 : i64
    %a2 = func.call @t_expect(%a1, %same, %k) : (i64, i1, i64) -> i64
    return %a2 : i64
  }

  func.func @test_tga() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %tga_img = llvm.mlir.addressof @tga_img : !llvm.ptr
    %tga_img_w = llvm.mlir.addressof @tga_img_want : !llvm.ptr
    %tga_img_l = arith.constant 30 : i64
    %tga_img_n = arith.constant 4 : i64
    %tga_img_k = arith.constant 1 : i64
    %a1 = func.call @dec(%c0, %tga_img, %tga_img_l, %tga_img_w, %tga_img_n, %tga_img_k) : (i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %tga_rle = llvm.mlir.addressof @tga_rle : !llvm.ptr
    %tga_rle_w = llvm.mlir.addressof @tga_rle_want : !llvm.ptr
    %tga_rle_l = arith.constant 26 : i64
    %tga_rle_n = arith.constant 4 : i64
    %tga_rle_k = arith.constant 3 : i64
    %a3 = func.call @dec(%a1, %tga_rle, %tga_rle_l, %tga_rle_w, %tga_rle_n, %tga_rle_k) : (i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %tga_bottomup = llvm.mlir.addressof @tga_bottomup : !llvm.ptr
    %tga_bottomup_w = llvm.mlir.addressof @tga_bottomup_want : !llvm.ptr
    %tga_bottomup_l = arith.constant 30 : i64
    %tga_bottomup_n = arith.constant 4 : i64
    %tga_bottomup_k = arith.constant 5 : i64
    %a5 = func.call @dec(%a3, %tga_bottomup, %tga_bottomup_l, %tga_bottomup_w, %tga_bottomup_n, %tga_bottomup_k) : (i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %tga_bottomright = llvm.mlir.addressof @tga_bottomright : !llvm.ptr
    %tga_bottomright_w = llvm.mlir.addressof @tga_bottomright_want : !llvm.ptr
    %tga_bottomright_l = arith.constant 30 : i64
    %tga_bottomright_n = arith.constant 4 : i64
    %tga_bottomright_k = arith.constant 7 : i64
    %a7 = func.call @dec(%a5, %tga_bottomright, %tga_bottomright_l, %tga_bottomright_w, %tga_bottomright_n, %tga_bottomright_k) : (i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %tga_cmap = llvm.mlir.addressof @tga_cmap : !llvm.ptr
    %tga_cmap_w = llvm.mlir.addressof @tga_cmap_want : !llvm.ptr
    %tga_cmap_l = arith.constant 27 : i64
    %tga_cmap_n = arith.constant 2 : i64
    %tga_cmap_k = arith.constant 9 : i64
    %a9 = func.call @dec(%a7, %tga_cmap, %tga_cmap_l, %tga_cmap_w, %tga_cmap_n, %tga_cmap_k) : (i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %tga_gray = llvm.mlir.addressof @tga_gray : !llvm.ptr
    %tga_gray_w = llvm.mlir.addressof @tga_gray_want : !llvm.ptr
    %tga_gray_l = arith.constant 22 : i64
    %tga_gray_n = arith.constant 3 : i64
    %tga_gray_k = arith.constant 11 : i64
    %a11 = func.call @dec(%a9, %tga_gray, %tga_gray_l, %tga_gray_w, %tga_gray_n, %tga_gray_k) : (i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %tga_alpha = llvm.mlir.addressof @tga_alpha : !llvm.ptr
    %tga_alpha_w = llvm.mlir.addressof @tga_alpha_want : !llvm.ptr
    %tga_alpha_l = arith.constant 26 : i64
    %tga_alpha_n = arith.constant 2 : i64
    %tga_alpha_k = arith.constant 13 : i64
    %a13 = func.call @dec(%a11, %tga_alpha, %tga_alpha_l, %tga_alpha_w, %tga_alpha_n, %tga_alpha_k) : (i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %tga_16 = llvm.mlir.addressof @tga_16 : !llvm.ptr
    %tga_16_w = llvm.mlir.addressof @tga_16_want : !llvm.ptr
    %tga_16_l = arith.constant 22 : i64
    %tga_16_n = arith.constant 2 : i64
    %tga_16_k = arith.constant 15 : i64
    %a15 = func.call @dec(%a13, %tga_16, %tga_16_l, %tga_16_w, %tga_16_n, %tga_16_k) : (i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    // tga_info of the colour-mapped image: 2 x 1, type 1, depth 8.
    %info = llvm.alloca %c1 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
    %ri = llvm.call @tga_info(%tga_cmap, %tga_cmap_l, %info) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %ki = arith.constant 17 : i64
    %b0 = func.call @t_expect_eq(%a15, %ri, %c0, %ki) : (i64, i64, i64, i64) -> i64
    %iw = llvm.load %info : !llvm.ptr -> i64
    %p3 = llvm.getelementptr %info[3] : (!llvm.ptr) -> !llvm.ptr, i64
    %idep = llvm.load %p3 : !llvm.ptr -> i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %b1 = func.call @t_expect_eq(%b0, %iw, %c2, %ki) : (i64, i64, i64, i64) -> i64
    %b2 = func.call @t_expect_eq(%b1, %idep, %c8, %ki) : (i64, i64, i64, i64) -> i64
    %out = llvm.alloca %c1 x !llvm.array<4 x i32> : (i64) -> !llvm.ptr
    // Output room for 3 of 4 pixels.
    %c3 = arith.constant 3 : i64
    %e1 = llvm.call @tga_decode(%tga_img, %tga_img_l, %out, %c3) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %k1 = arith.constant 18 : i64
    %b3 = func.call @t_expect_eq(%b2, %e1, %cm1, %k1) : (i64, i64, i64, i64) -> i64
    // Last pixel byte missing.
    %c4 = arith.constant 4 : i64
    %tl = arith.subi %tga_img_l, %c1 : i64
    %e2 = llvm.call @tga_decode(%tga_img, %tl, %out, %c4) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %k2 = arith.constant 19 : i64
    %b4 = func.call @t_expect_eq(%b3, %e2, %cm1, %k2) : (i64, i64, i64, i64) -> i64
    %bi = llvm.mlir.addressof @tga_badidx : !llvm.ptr
    %bil = arith.constant 22 : i64
    %e3 = llvm.call @tga_decode(%bi, %bil, %out, %c4) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %k3 = arith.constant 20 : i64
    %b5 = func.call @t_expect_eq(%b4, %e3, %cm1, %k3) : (i64, i64, i64, i64) -> i64
    %ov = llvm.mlir.addressof @tga_over : !llvm.ptr
    %ovl = arith.constant 22 : i64
    %e4 = llvm.call @tga_decode(%ov, %ovl, %out, %c4) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %k4 = arith.constant 21 : i64
    %b6 = func.call @t_expect_eq(%b5, %e4, %cm1, %k4) : (i64, i64, i64, i64) -> i64
    return %b6 : i64
  }
}
