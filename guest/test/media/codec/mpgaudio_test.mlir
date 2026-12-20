// media/codec/mpgaudio: MPEG-1 Layer III frame header parsing.  Returns 0 or
// the number of the first failed check.
module {
  llvm.func @mpgaudio_parse(!llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  func.func private @t_memeq(!llvm.ptr, !llvm.ptr, i64) -> i1

  // 128 kbit/s, 44.1 kHz, stereo, no padding: 417-byte frames.
  llvm.mlir.global internal constant @mpg_frame("\FF\FB\90\00")
  llvm.mlir.global internal constant @mpg_expect(dense<[128000, 44100, 2, 417]> : tensor<4xi64>) : !llvm.array<4 x i64>
  // 64 kbit/s, 44.1 kHz, stereo: 208-byte frames.
  llvm.mlir.global internal constant @mpg_frame2("\FF\FBP\00")
  llvm.mlir.global internal constant @mpg_expect2(dense<[64000, 44100, 2, 208]> : tensor<4xi64>) : !llvm.array<4 x i64>

  func.func @test_mpgaudio() -> i64 attributes {test.pure} {
    %one = arith.constant 1 : i32
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c32 = arith.constant 32 : i64
    %out = llvm.alloca %one x !llvm.array<4 x i64> : (i32) -> !llvm.ptr
    %out2 = llvm.alloca %one x !llvm.array<4 x i64> : (i32) -> !llvm.ptr
    %f1 = llvm.mlir.addressof @mpg_frame : !llvm.ptr
    %w1 = llvm.mlir.addressof @mpg_expect : !llvm.ptr
    %f2 = llvm.mlir.addressof @mpg_frame2 : !llvm.ptr
    %w2 = llvm.mlir.addressof @mpg_expect2 : !llvm.ptr
    %r1 = llvm.call @mpgaudio_parse(%f1, %c4, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %s1 = func.call @t_memeq(%out, %w1, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %r2 = llvm.call @mpgaudio_parse(%f2, %c4, %out2) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %s2 = func.call @t_memeq(%out2, %w2, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a1 = func.call @t_expect_eq(%c0, %r1, %c4, %c1) : (i64, i64, i64, i64) -> i64
    %a2 = func.call @t_expect(%a1, %s1, %c2) : (i64, i1, i64) -> i64
    %a3 = func.call @t_expect_eq(%a2, %r2, %c4, %c3) : (i64, i64, i64, i64) -> i64
    %a4 = func.call @t_expect(%a3, %s2, %c4) : (i64, i1, i64) -> i64
    return %a4 : i64
  }
}
