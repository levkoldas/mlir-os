// media/codec/aacadts: parse of AAC-LC 44.1 kHz stereo ADTS headers without
// and with the CRC word, and rejection of a wrong syncword, a reserved
// frequency index and a short buffer.  Returns 0 or the number of the first
// failed check.
module {
  llvm.func @aac_adts_parse(!llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  func.func private @t_memeq(!llvm.ptr, !llvm.ptr, i64) -> i1

  llvm.mlir.global internal constant @aa_hdr("\FF\F1P\80\10\1F\FC")
  // profile 1, index 4 (44100 Hz), 2 channels, 128-byte frame, 1 block.
  llvm.mlir.global internal constant @aa_want(dense<[1, 4, 44100, 2, 128, 1]> : tensor<6xi64>) : !llvm.array<6 x i64>
  // The same with protection_absent 0 (a CRC word follows: 9-byte header).
  llvm.mlir.global internal constant @aa_crc("\FF\F0P\80\10\1F\FC\12\34")
  // Syncword 0xFFE.
  llvm.mlir.global internal constant @aa_nosync("\FF\E1P\80\10\1F\FC")
  // Frequency index 13.
  llvm.mlir.global internal constant @aa_fi13("\FF\F1t\80\10\1F\FC")

  func.func @test_aacadts() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c9 = arith.constant 9 : i64
    %c48 = arith.constant 48 : i64
    %cm1 = arith.constant -1 : i64
    %out = llvm.alloca %c6 x i64 : (i64) -> !llvm.ptr
    %hdr = llvm.mlir.addressof @aa_hdr : !llvm.ptr
    %want = llvm.mlir.addressof @aa_want : !llvm.ptr
    %np = llvm.call @aac_adts_parse(%hdr, %c7, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %r1 = func.call @t_expect_eq(%c0, %np, %c7, %c1) : (i64, i64, i64, i64) -> i64
    %pok = func.call @t_memeq(%out, %want, %c48) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %r2 = func.call @t_expect(%r1, %pok, %c2) : (i64, i1, i64) -> i64
    %crc = llvm.mlir.addressof @aa_crc : !llvm.ptr
    %nc = llvm.call @aac_adts_parse(%crc, %c9, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %r3 = func.call @t_expect_eq(%r2, %nc, %c9, %c3) : (i64, i64, i64, i64) -> i64
    %cok = func.call @t_memeq(%out, %want, %c48) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %r4 = func.call @t_expect(%r3, %cok, %c4) : (i64, i1, i64) -> i64
    %ns = llvm.mlir.addressof @aa_nosync : !llvm.ptr
    %e1 = llvm.call @aac_adts_parse(%ns, %c7, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %r5 = func.call @t_expect_eq(%r4, %e1, %cm1, %c5) : (i64, i64, i64, i64) -> i64
    %fi = llvm.mlir.addressof @aa_fi13 : !llvm.ptr
    %e2 = llvm.call @aac_adts_parse(%fi, %c7, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %r6 = func.call @t_expect_eq(%r5, %e2, %cm1, %c6) : (i64, i64, i64, i64) -> i64
    %e3 = llvm.call @aac_adts_parse(%hdr, %c6, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %r7 = func.call @t_expect_eq(%r6, %e3, %cm1, %c7) : (i64, i64, i64, i64) -> i64
    return %r7 : i64
  }
}
