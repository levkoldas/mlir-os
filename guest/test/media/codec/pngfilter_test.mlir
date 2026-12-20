// media/codec/pngfilter: png_unfilter on one 6-byte RGB scanline (bpp 3)
// under every filter type, and rejection of type 5.
// test_pngfilter_roundtrip: for bpp 1, 2, 3, 4 (the vector path), 6 and 8
// and every filter type, a 96-byte pseudo-random scanline over another
// filtered by png_filter and reconstructed in place by png_unfilter
// returns the original, and png_filter_cost equals the sum of the written
// residuals as signed bytes.  Each test returns 0 or the number of the
// first failed check.
module {
  llvm.func @png_unfilter(i64, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
  llvm.func @png_filter(i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64)
  llvm.func @png_filter_cost(i64, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  func.func private @t_memeq(!llvm.ptr, !llvm.ptr, i64) -> i1

  llvm.mlir.global internal constant @raw("\0A\14\1E(2<")
  llvm.mlir.global internal constant @prev("\01\02\03\04\05\06")
  llvm.mlir.global internal constant @want0("\0A\14\1E(2<")
  llvm.mlir.global internal constant @want1("\0A\14\1E2FZ")
  llvm.mlir.global internal constant @want2("\0B\16!,7B")
  llvm.mlir.global internal constant @want3("\0A\15\1F/?N")
  llvm.mlir.global internal constant @want4("\0B\16!3H]")
  llvm.mlir.global internal constant @bpps(dense<[1, 2, 3, 4, 6, 8]> : tensor<6xi64>) : !llvm.array<6 x i64>

  // Unfilter a copy of @raw over @prev with filter `type` in out; acc'
  // records code when the call fails and code + 1 when out differs from
  // want.
  func.func private @unfilter_case(%acc: i64, %type: i64, %out: !llvm.ptr, %want: !llvm.ptr, %code: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c6 = arith.constant 6 : i64
    %raw = llvm.mlir.addressof @raw : !llvm.ptr
    %prev = llvm.mlir.addressof @prev : !llvm.ptr
    "llvm.intr.memcpy"(%out, %raw, %c6) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %rc = llvm.call @png_unfilter(%type, %out, %prev, %c6, %c3) : (i64, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %r1 = func.call @t_expect_eq(%acc, %rc, %c0, %code) : (i64, i64, i64, i64) -> i64
    %same = func.call @t_memeq(%out, %want, %c6) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %code2 = arith.addi %code, %c1 : i64
    %r2 = func.call @t_expect(%r1, %same, %code2) : (i64, i1, i64) -> i64
    return %r2 : i64
  }

  func.func @test_pngfilter() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c9 = arith.constant 9 : i64
    %c11 = arith.constant 11 : i64
    %cm1 = arith.constant -1 : i64
    %out = llvm.alloca %c6 x i8 : (i64) -> !llvm.ptr
    %w0 = llvm.mlir.addressof @want0 : !llvm.ptr
    %w1 = llvm.mlir.addressof @want1 : !llvm.ptr
    %w2 = llvm.mlir.addressof @want2 : !llvm.ptr
    %w3 = llvm.mlir.addressof @want3 : !llvm.ptr
    %w4 = llvm.mlir.addressof @want4 : !llvm.ptr
    %r0 = func.call @unfilter_case(%c0, %c0, %out, %w0, %c1) : (i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
    %r1 = func.call @unfilter_case(%r0, %c1, %out, %w1, %c3) : (i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
    %r2 = func.call @unfilter_case(%r1, %c2, %out, %w2, %c5) : (i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
    %r3 = func.call @unfilter_case(%r2, %c3, %out, %w3, %c7) : (i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
    %r4 = func.call @unfilter_case(%r3, %c4, %out, %w4, %c9) : (i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
    %prev = llvm.mlir.addressof @prev : !llvm.ptr
    %bad = llvm.call @png_unfilter(%c5, %out, %prev, %c6, %c3) : (i64, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %r5 = func.call @t_expect_eq(%r4, %bad, %cm1, %c11) : (i64, i64, i64, i64) -> i64
    return %r5 : i64
  }

  func.func @test_pngfilter_roundtrip() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c10 = arith.constant 10 : i64
    %c33 = arith.constant 33 : i64
    %c96 = arith.constant 96 : i64
    %c128 = arith.constant 128 : i64
    %c255 = arith.constant 255 : i64
    %c256 = arith.constant 256 : i64
    %mul = arith.constant 6364136223846793005 : i64
    %inc = arith.constant 1442695040888963407 : i64
    %cur = llvm.alloca %c96 x i8 : (i64) -> !llvm.ptr
    %prev = llvm.alloca %c96 x i8 : (i64) -> !llvm.ptr
    %res = llvm.alloca %c96 x i8 : (i64) -> !llvm.ptr
    // Smooth-ish bytes with noise, so every predictor is exercised.
    %st = scf.for %i = %c0 to %c96 step %c1 iter_args(%x = %c1) -> (i64) : i64 {
      %x1 = arith.muli %x, %mul : i64
      %x2 = arith.addi %x1, %inc : i64
      %nz = arith.shrui %x2, %c33 : i64
      %i3 = arith.muli %i, %c5 : i64
      %v = arith.addi %i3, %nz : i64
      %w = arith.andi %nz, %c255 : i64
      %v8 = arith.trunci %v : i64 to i8
      %w8 = arith.trunci %w : i64 to i8
      %cp = llvm.getelementptr %cur[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %pp = llvm.getelementptr %prev[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %v8, %cp : i8, !llvm.ptr
      llvm.store %w8, %pp : i8, !llvm.ptr
      scf.yield %x2 : i64
    }
    %bt = llvm.mlir.addressof @bpps : !llvm.ptr
    %r = scf.for %k = %c0 to %c6 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %bp = llvm.getelementptr %bt[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %bpp = llvm.load %bp : !llvm.ptr -> i64
      %ra = scf.for %t = %c0 to %c5 step %c1 iter_args(%a = %acc) -> (i64) : i64 {
        %code0 = arith.muli %k, %c10 : i64
        %code1 = arith.muli %t, %c2 : i64
        %code2 = arith.addi %code0, %code1 : i64
        %code = arith.addi %code2, %c1 : i64
        llvm.call @png_filter(%t, %cur, %prev, %res, %c96, %bpp) : (i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> ()
        %cost = llvm.call @png_filter_cost(%t, %cur, %prev, %c96, %bpp) : (i64, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
        %sum = scf.for %i = %c0 to %c96 step %c1 iter_args(%s = %c0) -> (i64) : i64 {
          %rp = llvm.getelementptr %res[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %rv = llvm.load %rp : !llvm.ptr -> i8
          %r64 = arith.extui %rv : i8 to i64
          %neg = arith.subi %c256, %r64 : i64
          %low = arith.cmpi ult, %r64, %c128 : i64
          %m = arith.select %low, %r64, %neg : i64
          %s1 = arith.addi %s, %m : i64
          scf.yield %s1 : i64
        }
        %a1 = func.call @t_expect_eq(%a, %cost, %sum, %code) : (i64, i64, i64, i64) -> i64
        %u = llvm.call @png_unfilter(%t, %res, %prev, %c96, %bpp) : (i64, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
        %same = func.call @t_memeq(%res, %cur, %c96) : (!llvm.ptr, !llvm.ptr, i64) -> i1
        %code3 = arith.addi %code, %c1 : i64
        %a2 = func.call @t_expect(%a1, %same, %code3) : (i64, i1, i64) -> i64
        scf.yield %a2 : i64
      }
      scf.yield %ra : i64
    }
    return %r : i64
  }
}
