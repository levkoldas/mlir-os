// media/codec/bmp: header parsing, 24-bit / 16-bit (BI_BITFIELDS R5G6B5 and
// BI_RGB X1R5G5B5) / 8-bit palette / RLE8 decoding.  Each test returns 0 or the number of the first failed
// check.
module {
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @bmp_parse(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @bmp_decode(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @bmp_rle8_decode(!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_memeq(!llvm.ptr, !llvm.ptr, i64) -> i1

  // 2x2 24-bit bottom-up: stored rows (bottom first) BGR 09 08 07 | 0C 0B 0A
  // and 03 02 01 | 06 05 04, each padded to 8 bytes.
  llvm.mlir.global internal constant @rgb24("BMF\00\00\00\00\00\00\006\00\00\00(\00\00\00\02\00\00\00\02\00\00\00\01\00\18\00\00\00\00\00\10\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\09\08\07\0C\0B\0A\00\00\03\02\01\06\05\04\00\00")
  // Pixel data offset 0 (inside the header).
  llvm.mlir.global internal constant @rgb24_badoff("BMF\00\00\00\00\00\00\00\00\00\00\00(\00\00\00\02\00\00\00\02\00\00\00\01\00\18\00\00\00\00\00\10\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\09\08\07\0C\0B\0A\00\00\03\02\01\06\05\04\00\00")
  // Height 100 with two rows of data.
  llvm.mlir.global internal constant @rgb24_bigh("BMF\00\00\00\00\00\00\006\00\00\00(\00\00\00\02\00\00\00d\00\00\00\01\00\18\00\00\00\00\00\10\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\09\08\07\0C\0B\0A\00\00\03\02\01\06\05\04\00\00")
  // Width 0xAAAAAAAA, height 0x80000000.
  llvm.mlir.global internal constant @rgb24_huge("BMF\00\00\00\00\00\00\006\00\00\00(\00\00\00\AA\AA\AA\AA\00\00\00\80\01\00\18\00\00\00\00\00\10\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00")
  llvm.mlir.global internal constant @rgba4("\01\02\03\FF\04\05\06\FF\07\08\09\FF\0A\0B\0C\FF")
  // 2x1 16-bit BI_BITFIELDS R5G6B5 (masks after the 40-byte header): red,
  // green.
  llvm.mlir.global internal constant @bf565("BMF\00\00\00\00\00\00\00B\00\00\00(\00\00\00\02\00\00\00\01\00\00\00\01\00\10\00\03\00\00\00\04\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\F8\00\00\E0\07\00\00\1F\00\00\00\00\F8\E0\07")
  llvm.mlir.global internal constant @bf565_rgba("\FF\00\00\FF\00\FF\00\FF")
  // 2x1 16-bit BI_RGB (X1R5G5B5): red, blue.
  llvm.mlir.global internal constant @rgb555("BM:\00\00\00\00\00\00\006\00\00\00(\00\00\00\02\00\00\00\01\00\00\00\01\00\10\00\00\00\00\00\04\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00|\1F\00")
  llvm.mlir.global internal constant @rgb555_rgba("\FF\00\00\FF\00\00\FF\FF")
  // 2x2 8-bit top-down (height -2), 2-entry palette BGRx 10 20 30 / 40 50 60,
  // rows {0, 1} and {1, 0}.
  llvm.mlir.global internal constant @pal8("BMF\00\00\00\00\00\00\00>\00\00\00(\00\00\00\02\00\00\00\FE\FF\FF\FF\01\00\08\00\00\00\00\00\08\00\00\00\00\00\00\00\00\00\00\00\02\00\00\00\00\00\00\00\10 0\00@P`\00\00\01\00\00\01\00\00\00")
  llvm.mlir.global internal constant @pal8_rgba("0 \10\FF`P@\FF`P@\FF0 \10\FF")
  // 2x2 BI_RLE8 bottom-up, same palette: stored row 0 = run 2 x index 1, EOL;
  // stored row 1 = run 1 x 0, run 1 x 1, end of bitmap.
  llvm.mlir.global internal constant @rle8("BMH\00\00\00\00\00\00\00>\00\00\00(\00\00\00\02\00\00\00\02\00\00\00\01\00\08\00\01\00\00\00\0A\00\00\00\00\00\00\00\00\00\00\00\02\00\00\00\00\00\00\00\10 0\00@P`\00\02\01\00\00\01\00\01\01\00\01")
  llvm.mlir.global internal constant @rle8_rgba("0 \10\FF`P@\FF`P@\FF`P@\FF")
  // RLE8 streams for a 5x1 image: run 2 x 1, absolute {2, 3, 4} + pad, EOL;
  // and delta (3, 0), run 1 x 8, EOL.
  llvm.mlir.global internal constant @rle_runs("\02\01\00\03\02\03\04\00\00\00")
  llvm.mlir.global internal constant @rle_runs_idx("\01\01\02\03\04")
  llvm.mlir.global internal constant @rle_delta("\00\02\03\00\01\08\00\00")
  llvm.mlir.global internal constant @rle_delta_idx("\00\00\00\08\00")
  // A run of 3 in a 2-pixel row.
  llvm.mlir.global internal constant @rle_wide("\03\01")

  func.func private @field(%info: !llvm.ptr, %k: i64, %want: i64) -> i1 {
    %p = llvm.getelementptr %info[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %p : !llvm.ptr -> i64
    %r = arith.cmpi eq, %v, %want : i64
    return %r : i1
  }

  func.func @test_bmp_parse() -> i64 attributes {test.pure} {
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
    %c24 = arith.constant 24 : i64
    %c54 = arith.constant 54 : i64
    %c62 = arith.constant 62 : i64
    %c70 = arith.constant 70 : i64
    %info = llvm.alloca %one x !llvm.array<8 x i64> : (i32) -> !llvm.ptr
    %blob = llvm.mlir.addressof @rgb24 : !llvm.ptr
    %p = llvm.call @bmp_parse(%blob, %c70, %info) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %pok = arith.cmpi eq, %p, %c0 : i64
    %r1 = func.call @t_expect(%c0, %pok, %c1) : (i64, i1, i64) -> i64
    %f0 = func.call @field(%info, %c0, %c2) : (!llvm.ptr, i64, i64) -> i1
    %f1 = func.call @field(%info, %c1, %c2) : (!llvm.ptr, i64, i64) -> i1
    %f2 = func.call @field(%info, %c2, %c24) : (!llvm.ptr, i64, i64) -> i1
    %f3 = func.call @field(%info, %c3, %c54) : (!llvm.ptr, i64, i64) -> i1
    %f4 = func.call @field(%info, %c4, %c16) : (!llvm.ptr, i64, i64) -> i1
    %f5 = func.call @field(%info, %c5, %c0) : (!llvm.ptr, i64, i64) -> i1
    %f6 = func.call @field(%info, %c6, %c0) : (!llvm.ptr, i64, i64) -> i1
    %f7 = func.call @field(%info, %c7, %c0) : (!llvm.ptr, i64, i64) -> i1
    %a0 = arith.andi %f0, %f1 : i1
    %a1 = arith.andi %a0, %f2 : i1
    %a2 = arith.andi %a1, %f3 : i1
    %a3 = arith.andi %a2, %f4 : i1
    %a4 = arith.andi %a3, %f5 : i1
    %a5 = arith.andi %a4, %f6 : i1
    %a6 = arith.andi %a5, %f7 : i1
    %r2 = func.call @t_expect(%r1, %a6, %c2) : (i64, i1, i64) -> i64
    // 8-bit top-down with a 2-entry palette.
    %pal = llvm.mlir.addressof @pal8 : !llvm.ptr
    %q = llvm.call @bmp_parse(%pal, %c70, %info) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %qok = arith.cmpi eq, %q, %c0 : i64
    %r3 = func.call @t_expect(%r2, %qok, %c3) : (i64, i1, i64) -> i64
    %g1 = func.call @field(%info, %c1, %c2) : (!llvm.ptr, i64, i64) -> i1
    %g2 = func.call @field(%info, %c2, %c8) : (!llvm.ptr, i64, i64) -> i1
    %g3 = func.call @field(%info, %c3, %c62) : (!llvm.ptr, i64, i64) -> i1
    %g6 = func.call @field(%info, %c6, %c1) : (!llvm.ptr, i64, i64) -> i1
    %g7 = func.call @field(%info, %c7, %c2) : (!llvm.ptr, i64, i64) -> i1
    %b0 = arith.andi %g1, %g2 : i1
    %b1 = arith.andi %b0, %g3 : i1
    %b2 = arith.andi %b1, %g6 : i1
    %b3 = arith.andi %b2, %g7 : i1
    %r4 = func.call @t_expect(%r3, %b3, %c4) : (i64, i1, i64) -> i64
    return %r4 : i64
  }

  func.func @test_bmp_decode_rgb24() -> i64 attributes {test.pure} {
    %one = arith.constant 1 : i32
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %c54 = arith.constant 54 : i64
    %c60 = arith.constant 60 : i64
    %c70 = arith.constant 70 : i64
    %cm1 = arith.constant -1 : i64
    %out = llvm.alloca %one x !llvm.array<16 x i8> : (i32) -> !llvm.ptr
    %blob = llvm.mlir.addressof @rgb24 : !llvm.ptr
    %want = llvm.mlir.addressof @rgba4 : !llvm.ptr
    %n = llvm.call @bmp_decode(%blob, %c70, %out, %c16) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %nok = arith.cmpi eq, %n, %c4 : i64
    %r1 = func.call @t_expect(%c0, %nok, %c1) : (i64, i1, i64) -> i64
    %s = func.call @t_memeq(%out, %want, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %r2 = func.call @t_expect(%r1, %s, %c2) : (i64, i1, i64) -> i64
    %badoff = llvm.mlir.addressof @rgb24_badoff : !llvm.ptr
    %e1 = llvm.call @bmp_decode(%badoff, %c70, %out, %c16) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %k1 = arith.cmpi eq, %e1, %cm1 : i64
    %r3 = func.call @t_expect(%r2, %k1, %c3) : (i64, i1, i64) -> i64
    %bigh = llvm.mlir.addressof @rgb24_bigh : !llvm.ptr
    %e2 = llvm.call @bmp_decode(%bigh, %c70, %out, %c16) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %k2 = arith.cmpi eq, %e2, %cm1 : i64
    %r4 = func.call @t_expect(%r3, %k2, %c4) : (i64, i1, i64) -> i64
    %e3 = llvm.call @bmp_decode(%blob, %c60, %out, %c16) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %k3 = arith.cmpi eq, %e3, %cm1 : i64
    %r5 = func.call @t_expect(%r4, %k3, %c5) : (i64, i1, i64) -> i64
    %huge = llvm.mlir.addressof @rgb24_huge : !llvm.ptr
    %e4 = llvm.call @bmp_decode(%huge, %c54, %out, %c16) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %k4 = arith.cmpi eq, %e4, %cm1 : i64
    %r6 = func.call @t_expect(%r5, %k4, %c6) : (i64, i1, i64) -> i64
    // Output one byte too small.
    %e5 = llvm.call @bmp_decode(%blob, %c70, %out, %c15) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %k5 = arith.cmpi eq, %e5, %cm1 : i64
    %r7 = func.call @t_expect(%r6, %k5, %c7) : (i64, i1, i64) -> i64
    return %r7 : i64
  }

  func.func @test_bmp_decode_palette() -> i64 attributes {test.pure} {
    %one = arith.constant 1 : i32
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c16 = arith.constant 16 : i64
    %c63 = arith.constant 63 : i64
    %c70 = arith.constant 70 : i64
    %c72 = arith.constant 72 : i64
    %cm1 = arith.constant -1 : i64
    %out = llvm.alloca %one x !llvm.array<16 x i8> : (i32) -> !llvm.ptr
    %copy = llvm.alloca %one x !llvm.array<72 x i8> : (i32) -> !llvm.ptr
    %pal = llvm.mlir.addressof @pal8 : !llvm.ptr
    %palw = llvm.mlir.addressof @pal8_rgba : !llvm.ptr
    %n = llvm.call @bmp_decode(%pal, %c70, %out, %c16) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %nok = arith.cmpi eq, %n, %c4 : i64
    %r1 = func.call @t_expect(%c0, %nok, %c1) : (i64, i1, i64) -> i64
    %s = func.call @t_memeq(%out, %palw, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %r2 = func.call @t_expect(%r1, %s, %c2) : (i64, i1, i64) -> i64
    // Index 2 is outside the 2-entry palette.
    %cp = llvm.call @memcpy(%copy, %pal, %c70) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %ip = llvm.getelementptr %copy[%c63] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %two = arith.constant 2 : i8
    llvm.store %two, %ip : i8, !llvm.ptr
    %e = llvm.call @bmp_decode(%copy, %c70, %out, %c16) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %eok = arith.cmpi eq, %e, %cm1 : i64
    %r3 = func.call @t_expect(%r2, %eok, %c3) : (i64, i1, i64) -> i64
    // BI_RLE8 through the full decoder, rows flipped to top-down.
    %rle = llvm.mlir.addressof @rle8 : !llvm.ptr
    %rlew = llvm.mlir.addressof @rle8_rgba : !llvm.ptr
    %m = llvm.call @bmp_decode(%rle, %c72, %out, %c16) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %mok = arith.cmpi eq, %m, %c4 : i64
    %r4 = func.call @t_expect(%r3, %mok, %c4) : (i64, i1, i64) -> i64
    %t = func.call @t_memeq(%out, %rlew, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %r5 = func.call @t_expect(%r4, %t, %c5) : (i64, i1, i64) -> i64
    return %r5 : i64
  }

  func.func @test_bmp_rle8_decode() -> i64 attributes {test.pure} {
    %one = arith.constant 1 : i32
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %cm1 = arith.constant -1 : i64
    %out = llvm.alloca %one x !llvm.array<8 x i8> : (i32) -> !llvm.ptr
    %runs = llvm.mlir.addressof @rle_runs : !llvm.ptr
    %runsw = llvm.mlir.addressof @rle_runs_idx : !llvm.ptr
    %n = llvm.call @bmp_rle8_decode(%runs, %c10, %c5, %c1, %out, %c8) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
    %nok = arith.cmpi eq, %n, %c5 : i64
    %r1 = func.call @t_expect(%c0, %nok, %c1) : (i64, i1, i64) -> i64
    %s = func.call @t_memeq(%out, %runsw, %c5) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %r2 = func.call @t_expect(%r1, %s, %c2) : (i64, i1, i64) -> i64
    %delta = llvm.mlir.addressof @rle_delta : !llvm.ptr
    %deltaw = llvm.mlir.addressof @rle_delta_idx : !llvm.ptr
    %m = llvm.call @bmp_rle8_decode(%delta, %c8, %c5, %c1, %out, %c8) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
    %mok = arith.cmpi eq, %m, %c5 : i64
    %r3 = func.call @t_expect(%r2, %mok, %c3) : (i64, i1, i64) -> i64
    %t = func.call @t_memeq(%out, %deltaw, %c5) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %r4 = func.call @t_expect(%r3, %t, %c4) : (i64, i1, i64) -> i64
    %wide = llvm.mlir.addressof @rle_wide : !llvm.ptr
    %e = llvm.call @bmp_rle8_decode(%wide, %c2, %c2, %c1, %out, %c8) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
    %eok = arith.cmpi eq, %e, %cm1 : i64
    %r5 = func.call @t_expect(%r4, %eok, %c5) : (i64, i1, i64) -> i64
    // The absolute run {2, 3, 4} overruns a 2-pixel row.
    %f = llvm.call @bmp_rle8_decode(%runs, %c10, %c2, %c1, %out, %c8) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
    %fok = arith.cmpi eq, %f, %cm1 : i64
    %r6 = func.call @t_expect(%r5, %fok, %c6) : (i64, i1, i64) -> i64
    return %r6 : i64
  }

  func.func @test_bmp_decode_16() -> i64 attributes {test.pure} {
    %one = arith.constant 1 : i32
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c58 = arith.constant 58 : i64
    %c62 = arith.constant 62 : i64
    %c70 = arith.constant 70 : i64
    %out = llvm.alloca %one x !llvm.array<8 x i8> : (i32) -> !llvm.ptr
    %a = llvm.mlir.addressof @bf565 : !llvm.ptr
    %n = llvm.call @bmp_decode(%a, %c70, %out, %c8) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %nok = arith.cmpi eq, %n, %c2 : i64
    %r1 = func.call @t_expect(%c0, %nok, %c1) : (i64, i1, i64) -> i64
    %aw = llvm.mlir.addressof @bf565_rgba : !llvm.ptr
    %s1 = func.call @t_memeq(%out, %aw, %c8) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %r2 = func.call @t_expect(%r1, %s1, %c2) : (i64, i1, i64) -> i64
    // Masks cut off by the end of the buffer.
    %t = llvm.call @bmp_decode(%a, %c62, %out, %c8) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %cm1 = arith.constant -1 : i64
    %tok = arith.cmpi eq, %t, %cm1 : i64
    %r3 = func.call @t_expect(%r2, %tok, %c3) : (i64, i1, i64) -> i64
    %b = llvm.mlir.addressof @rgb555 : !llvm.ptr
    %m = llvm.call @bmp_decode(%b, %c58, %out, %c8) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %mok = arith.cmpi eq, %m, %c2 : i64
    %r4 = func.call @t_expect(%r3, %mok, %c4) : (i64, i1, i64) -> i64
    %bw = llvm.mlir.addressof @rgb555_rgba : !llvm.ptr
    %s2 = func.call @t_memeq(%out, %bw, %c8) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %c5 = arith.constant 5 : i64
    %r5 = func.call @t_expect(%r4, %s2, %c5) : (i64, i1, i64) -> i64
    return %r5 : i64
  }
}
