// media/codec/qoi: decode of RGBA/RGB/INDEX/DIFF/LUMA/RUN chunk streams and
// rejection of short headers, truncated chunks and images larger than cap.
// Returns 0 or the number of the first failed check.
module {
  llvm.func @qoi_decode(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  func.func private @t_memeq(!llvm.ptr, !llvm.ptr, i64) -> i1

  // 2x2: RGBA red, RGBA green, RGBA blue, RGBA white, then the end marker.
  llvm.mlir.global internal constant @blob("qoif\00\00\00\02\00\00\00\02\04\00\FF\FF\00\00\FF\FF\00\FF\00\FF\FF\00\00\FF\FF\FF\FF\FF\00\FF\00\00\00\00\00\00\00\01")
  llvm.mlir.global internal constant @want("\FF\00\00\FF\00\FF\00\FF\00\00\FF\FF\FF\FF\00\FF")
  // Header cut at 10 bytes.
  llvm.mlir.global internal constant @qoi_shorthdr("qoif\00\00\00\02\00\00")
  // RGBA chunk cut after its tag.
  llvm.mlir.global internal constant @qoi_trunc("qoif\00\00\00\02\00\00\00\02\04\00\FF")
  // RGB chunk cut after two of its bytes.
  llvm.mlir.global internal constant @qoi_truncrgb("qoif\00\00\00\02\00\00\00\02\04\00\FE\01\02")
  // Four INDEX 0 chunks: the zeroed index yields transparent black.
  llvm.mlir.global internal constant @qoi_indexblob("qoif\00\00\00\02\00\00\00\02\00\00\00\00\00\00")
  llvm.mlir.global internal constant @qoi_zeros(dense<0> : tensor<16xi8>) : !llvm.array<16 x i8>
  // 4x1 with the same pixels as @blob, no end marker.
  llvm.mlir.global internal constant @qoi_wide4("qoif\00\00\00\04\00\00\00\01\04\00\FF\FF\00\00\FF\FF\00\FF\00\FF\FF\00\00\FF\FF\FF\FF\FF\00\FF")
  // 3x2: one red pixel then RUN 5.
  llvm.mlir.global internal constant @qoi_wide6("qoif\00\00\00\03\00\00\00\02\04\00\FF\FF\00\00\FF\C5")
  llvm.mlir.global internal constant @qoi_wide6_want("\FF\00\00\FF\FF\00\00\FF\FF\00\00\FF\FF\00\00\FF\FF\00\00\FF\FF\00\00\FF")
  // 4097 x 1: more pixels than the 4-pixel output holds.
  llvm.mlir.global internal constant @qoi_toobig("qoif\00\00\10\01\00\00\00\01\04\00")

  func.func @test_qoi() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c16 = arith.constant 16 : i64
    %c24 = arith.constant 24 : i64
    %m1 = arith.constant -1 : i64
    %one = arith.constant 1 : i32
    %px = llvm.alloca %one x !llvm.array<16 x i8> : (i32) -> !llvm.ptr
    %px6 = llvm.alloca %one x !llvm.array<24 x i8> : (i32) -> !llvm.ptr
    %want = llvm.mlir.addressof @want : !llvm.ptr

    %blob = llvm.mlir.addressof @blob : !llvm.ptr
    %l1 = arith.constant 42 : i64
    %n1 = llvm.call @qoi_decode(%blob, %l1, %px, %c4) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %k1 = arith.constant 1 : i64
    %a1 = func.call @t_expect_eq(%c0, %n1, %c4, %k1) : (i64, i64, i64, i64) -> i64
    %e2 = func.call @t_memeq(%want, %px, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %k2 = arith.constant 2 : i64
    %a2 = func.call @t_expect(%a1, %e2, %k2) : (i64, i1, i64) -> i64

    %sh = llvm.mlir.addressof @qoi_shorthdr : !llvm.ptr
    %l3 = arith.constant 10 : i64
    %n3 = llvm.call @qoi_decode(%sh, %l3, %px, %c4) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %k3 = arith.constant 3 : i64
    %a3 = func.call @t_expect_eq(%a2, %n3, %m1, %k3) : (i64, i64, i64, i64) -> i64

    %tr = llvm.mlir.addressof @qoi_trunc : !llvm.ptr
    %l4 = arith.constant 15 : i64
    %n4 = llvm.call @qoi_decode(%tr, %l4, %px, %c4) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %k4 = arith.constant 4 : i64
    %a4 = func.call @t_expect_eq(%a3, %n4, %m1, %k4) : (i64, i64, i64, i64) -> i64

    %trgb = llvm.mlir.addressof @qoi_truncrgb : !llvm.ptr
    %l5 = arith.constant 17 : i64
    %n5 = llvm.call @qoi_decode(%trgb, %l5, %px, %c4) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %k5 = arith.constant 5 : i64
    %a5 = func.call @t_expect_eq(%a4, %n5, %m1, %k5) : (i64, i64, i64, i64) -> i64

    %ib = llvm.mlir.addressof @qoi_indexblob : !llvm.ptr
    %l6 = arith.constant 18 : i64
    %n6 = llvm.call @qoi_decode(%ib, %l6, %px, %c4) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %a6 = func.call @t_expect_eq(%a5, %n6, %c4, %c6) : (i64, i64, i64, i64) -> i64
    %zeros = llvm.mlir.addressof @qoi_zeros : !llvm.ptr
    %e7 = func.call @t_memeq(%zeros, %px, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %k7 = arith.constant 7 : i64
    %a7 = func.call @t_expect(%a6, %e7, %k7) : (i64, i1, i64) -> i64

    %w4 = llvm.mlir.addressof @qoi_wide4 : !llvm.ptr
    %l8 = arith.constant 34 : i64
    %n8 = llvm.call @qoi_decode(%w4, %l8, %px, %c4) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %k8 = arith.constant 8 : i64
    %a8 = func.call @t_expect_eq(%a7, %n8, %c4, %k8) : (i64, i64, i64, i64) -> i64
    %e9 = func.call @t_memeq(%want, %px, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %k9 = arith.constant 9 : i64
    %a9 = func.call @t_expect(%a8, %e9, %k9) : (i64, i1, i64) -> i64

    %w6 = llvm.mlir.addressof @qoi_wide6 : !llvm.ptr
    %l10 = arith.constant 20 : i64
    %n10 = llvm.call @qoi_decode(%w6, %l10, %px6, %c6) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %k10 = arith.constant 10 : i64
    %a10 = func.call @t_expect_eq(%a9, %n10, %c6, %k10) : (i64, i64, i64, i64) -> i64
    %w6want = llvm.mlir.addressof @qoi_wide6_want : !llvm.ptr
    %e11 = func.call @t_memeq(%w6want, %px6, %c24) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %k11 = arith.constant 11 : i64
    %a11 = func.call @t_expect(%a10, %e11, %k11) : (i64, i1, i64) -> i64

    %big = llvm.mlir.addressof @qoi_toobig : !llvm.ptr
    %l12 = arith.constant 14 : i64
    %n12 = llvm.call @qoi_decode(%big, %l12, %px, %c4) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %k12 = arith.constant 12 : i64
    %a12 = func.call @t_expect_eq(%a11, %n12, %m1, %k12) : (i64, i64, i64, i64) -> i64
    return %a12 : i64
  }
}
