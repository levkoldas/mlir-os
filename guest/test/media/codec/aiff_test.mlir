// media/codec/aiff: COMM chunk of a 2-channel 16-bit 44.1 kHz file and the
// SSND chunk (offset, block size, data size, first frame) of a 4-byte
// sound file.  Returns 0 or the number of the first
// failed check.
// test_aiff_ssnd_bounds: an SSND offset past the chunk's 4 sound bytes is
// refused (it used to place the first frame past the buffer), and an odd
// 1-byte chunk before SSND is skipped with its pad byte (IFF).
module {
  llvm.func @aiff_parse_comm(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @aiff_parse_ssnd(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @aiff_ssnd_header(!llvm.ptr, i64, i64, !llvm.ptr) -> i64
  llvm.mlir.global internal constant @af_tiny("FORM\00\00\00\16AIFFSSND\00\00\00\0A\00\00\00\00\00\00\00\00\40\00")
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  func.func private @t_memeq(!llvm.ptr, !llvm.ptr, i64) -> i1

  llvm.mlir.global internal constant @af_file("FORM\00\00\00\1EAIFFCOMM\00\00\00\12\00\02\00\00\03\E8\00\10@\0E\ACD\00\00\00\00\00\00")
  // 2 channels, 1000 frames, 16 bits, rate 0x400E:0xAC44000000000000.
  llvm.mlir.global internal constant @af_expect(dense<[2, 1000, 16, 16398, -6033697600769622016]> : tensor<5xi64>) : !llvm.array<5 x i64>
  llvm.mlir.global internal constant @af_sound("FORM\00\00\00\18AIFFSSND\00\00\00\0C\00\00\00\00\00\00\00\00\01\02\03\04")
  llvm.mlir.global internal constant @af_bigoff("FORM\00\00\00\18AIFFSSND\00\00\00\0C\00\00\00\05\00\00\00\00\01\02\03\04")
  llvm.mlir.global internal constant @af_odd("FORM\00\00\00\22AIFFNAME\00\00\00\01x\00SSND\00\00\00\0C\00\00\00\00\00\00\00\00\01\02\03\04")
  llvm.mlir.global internal constant @af_odd_expect(dense<[0, 0, 4, 38]> : tensor<4xi64>) : !llvm.array<4 x i64>
  llvm.mlir.global internal constant @af_ssnd_expect(dense<[0, 0, 4, 28]> : tensor<4xi64>) : !llvm.array<4 x i64>

  func.func @test_aiff() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c24 = arith.constant 24 : i64
    %c32 = arith.constant 32 : i64
    %c38 = arith.constant 38 : i64
    %c40 = arith.constant 40 : i64
    %one = arith.constant 1 : i32
    %file = llvm.mlir.addressof @af_file : !llvm.ptr
    %want = llvm.mlir.addressof @af_expect : !llvm.ptr
    %sound = llvm.mlir.addressof @af_sound : !llvm.ptr
    %swant = llvm.mlir.addressof @af_ssnd_expect : !llvm.ptr
    %out = llvm.alloca %one x !llvm.array<5 x i64> : (i32) -> !llvm.ptr
    %sout = llvm.alloca %one x !llvm.array<4 x i64> : (i32) -> !llvm.ptr
    %nc = llvm.call @aiff_parse_comm(%file, %c38, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %r1 = func.call @t_expect_eq(%c0, %nc, %c5, %c1) : (i64, i64, i64, i64) -> i64
    %cok = func.call @t_memeq(%out, %want, %c40) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %r2 = func.call @t_expect(%r1, %cok, %c2) : (i64, i1, i64) -> i64
    %ns = llvm.call @aiff_parse_ssnd(%sound, %c32, %sout) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %r3 = func.call @t_expect_eq(%r2, %ns, %c4, %c3) : (i64, i64, i64, i64) -> i64
    %sok = func.call @t_memeq(%sout, %swant, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %r4 = func.call @t_expect(%r3, %sok, %c4) : (i64, i1, i64) -> i64
    return %r4 : i64
  }

  func.func @test_aiff_ssnd_bounds() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c32 = arith.constant 32 : i64
    %c42 = arith.constant 42 : i64
    %m1 = arith.constant -1 : i64
    %out = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    %big = llvm.mlir.addressof @af_bigoff : !llvm.ptr
    %n1 = llvm.call @aiff_parse_ssnd(%big, %c32, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %r1 = func.call @t_expect_eq(%c0, %n1, %m1, %c1) : (i64, i64, i64, i64) -> i64
    %odd = llvm.mlir.addressof @af_odd : !llvm.ptr
    %want = llvm.mlir.addressof @af_odd_expect : !llvm.ptr
    %n2 = llvm.call @aiff_parse_ssnd(%odd, %c42, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %r2 = func.call @t_expect_eq(%r1, %n2, %c4, %c2) : (i64, i64, i64, i64) -> i64
    %e = func.call @t_memeq(%out, %want, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %r3 = func.call @t_expect(%r2, %e, %c3) : (i64, i1, i64) -> i64
    %tiny = llvm.mlir.addressof @af_tiny : !llvm.ptr
    %c27 = arith.constant 27 : i64
    %c28 = arith.constant 28 : i64
    %c30 = arith.constant 30 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %n3 = llvm.call @aiff_ssnd_header(%tiny, %c28, %c30, %out) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %r4 = func.call @t_expect_eq(%r3, %n3, %c4, %c4) : (i64, i64, i64, i64) -> i64
    %n4 = llvm.call @aiff_ssnd_header(%tiny, %c27, %c30, %out) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %r5 = func.call @t_expect_eq(%r4, %n4, %m1, %c5) : (i64, i64, i64, i64) -> i64
    %n5 = llvm.call @aiff_parse_ssnd(%tiny, %c28, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %r6 = func.call @t_expect_eq(%r5, %n5, %m1, %c6) : (i64, i64, i64, i64) -> i64
    return %r6 : i64
  }
}
