// media/codec/wav: wav_parse's nine info fields for PCM (8/16/24-bit,
// WAVE_FORMAT_EXTENSIBLE), G.711 and IMA ADPCM files, wav_decode_s16 on the
// PCM ones (0 samples for the others), and rejection of malformed or
// unsupported files; wav_encode_s16 reproduces the 16-bit file byte for byte
// and rejects a short buffer or three channels.  test_wav_encode_law:
// wav_encode_g711 writes {1, -2, 300, -400, 5000, -32768} as a stereo
// mu-law and the first five as a mono A-law file byte for byte as
// expected (fmt chunk of 18 bytes, fact chunk, ITU-T G.191 line bytes from
// tools/audenc_check.py's reference quantiser, the odd A-law data padded),
// both parse back as format 7 / 6; bad channel counts, law, rate and IMA
// block aligns give -EINVAL and a buffer one byte short -ENOSPC.  Each test
// returns 0 or the number of the first failed check.
module {
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  func.func private @t_memeq(!llvm.ptr, !llvm.ptr, i64) -> i1
  llvm.func @wav_parse(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @wav_decode_s16(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @wav_encode_s16(!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @wav_encode_g711(!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @wav_encode_ima(!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i64

  // 16-bit mono 8 kHz, samples {1, -2, 300, -400}.
  llvm.mlir.global internal constant @w_pcm16("RIFF,\00\00\00WAVEfmt \10\00\00\00\01\00\01\00@\1F\00\00\80>\00\00\02\00\10\00data\08\00\00\00\01\00\FE\FF,\01p\FE") : !llvm.array<52 x i8>
  llvm.mlir.global internal constant @w_pcm16_s16(dense<[1, -2, 300, -400]> : tensor<4xi16>) : !llvm.array<4 x i16>
  // 8-bit mono (unsigned, offset 128): 0x80 0x90 0x70 0xFF.
  llvm.mlir.global internal constant @w_pcm8("RIFF(\00\00\00WAVEfmt \10\00\00\00\01\00\01\00@\1F\00\00\80>\00\00\01\00\08\00data\04\00\00\00\80\90p\FF") : !llvm.array<48 x i8>
  llvm.mlir.global internal constant @w_pcm8_s16(dense<[0, 4096, -4096, 32512]> : tensor<4xi16>) : !llvm.array<4 x i16>
  // 24-bit mono, {0, -2^23, 2^23 - 1} truncated to 16 bits.
  llvm.mlir.global internal constant @w_pcm24("RIFF-\00\00\00WAVEfmt \10\00\00\00\01\00\01\00@\1F\00\00\C0]\00\00\03\00\18\00data\09\00\00\00\00\00\00\00\00\80\FF\FF\7F") : !llvm.array<53 x i8>
  llvm.mlir.global internal constant @w_pcm24_s16(dense<[0, -32768, 32767]> : tensor<3xi16>) : !llvm.array<3 x i16>
  // WAVE_FORMAT_EXTENSIBLE PCM, 2 channels, 48 kHz, mask 3.
  llvm.mlir.global internal constant @w_ext("RIFFD\00\00\00WAVEfmt (\00\00\00\FE\FF\02\00\80\BB\00\00\00\EE\02\00\04\00\10\00\16\00\10\00\03\00\00\00\01\00\00\00\00\00\10\00\80\00\00\AA\008\9Bqdata\08\00\00\00d\00\9C\FF\07\00\F8\FF") : !llvm.array<76 x i8>
  llvm.mlir.global internal constant @w_ext_s16(dense<[100, -100, 7, -8]> : tensor<4xi16>) : !llvm.array<4 x i16>
  // mu-law mono.
  llvm.mlir.global internal constant @w_mulaw("RIFF'\00\00\00WAVEfmt \10\00\00\00\07\00\01\00@\1F\00\00@\1F\00\00\01\00\08\00data\03\00\00\00\00\7F\80") : !llvm.array<47 x i8>
  // A-law stereo.
  llvm.mlir.global internal constant @w_alaw("RIFF(\00\00\00WAVEfmt \10\00\00\00\06\00\02\00@\1F\00\00\80>\00\00\02\00\08\00data\04\00\00\00\00\7F\80\FF") : !llvm.array<48 x i8>
  // IMA ADPCM stereo, 16-byte blocks.
  llvm.mlir.global internal constant @w_ima("RIFF8\00\00\00WAVEfmt \14\00\00\00\11\00\02\00@\1F\00\00\00\F4\01\00\10\00\04\00\02\00\09\00data\10\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00") : !llvm.array<64 x i8>
  // The fmt chunk size runs past the end.
  llvm.mlir.global internal constant @w_bigchunk("RIFF,\00\00\00WAVEfmt \00\00\01\00\01\00\01\00@\1F\00\00\80>\00\00\02\00\10\00data\08\00\00\00\01\00\FE\FF,\01p\FE") : !llvm.array<52 x i8>
  // The data chunk header cut short.
  llvm.mlir.global internal constant @w_short("RIFF,\00\00\00WAVEfmt \10\00\00\00\01\00\01\00@\1F\00\00\80>\00\00\02\00\10\00data\08\00") : !llvm.array<42 x i8>
  // IMA ADPCM with a block align that is not 8 + 8k for stereo.
  llvm.mlir.global internal constant @w_imaalign("RIFF3\00\00\00WAVEfmt \10\00\00\00\11\00\02\00@\1F\00\00\C0\D4\01\00\0F\00\04\00data\0F\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00") : !llvm.array<59 x i8>
  // A-law with 16-bit samples.
  llvm.mlir.global internal constant @w_law16("RIFF(\00\00\00WAVEfmt \10\00\00\00\06\00\01\00@\1F\00\00\80>\00\00\02\00\10\00data\04\00\00\00\00\00\00\00") : !llvm.array<48 x i8>
  // IEEE float (format 3) is unsupported.
  llvm.mlir.global internal constant @w_tag3("RIFF(\00\00\00WAVEfmt \10\00\00\00\03\00\01\00@\1F\00\00\00}\00\00\04\00 \00data\04\00\00\00\00\00\00\00") : !llvm.array<48 x i8>

  func.func private @field(%info: !llvm.ptr, %k: i64) -> i64 {
    %p = llvm.getelementptr %info[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %p : !llvm.ptr -> i64
    return %v : i64
  }

  func.func @test_wav_pcm16() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c9 = arith.constant 9 : i64
    %buf = llvm.mlir.addressof @w_pcm16 : !llvm.ptr
    %len = arith.constant 52 : i64
    %info = llvm.alloca %c9 x i64 : (i64) -> !llvm.ptr
    %r = llvm.call @wav_parse(%buf, %len, %info) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %a0 = func.call @t_expect_eq(%c0, %r, %c0, %c1) : (i64, i64, i64, i64) -> i64
    %k0 = arith.constant 0 : i64
    %f0 = func.call @field(%info, %k0) : (!llvm.ptr, i64) -> i64
    %w0 = arith.constant 1 : i64
    %a1 = func.call @t_expect_eq(%a0, %f0, %w0, %c2) : (i64, i64, i64, i64) -> i64
    %k1 = arith.constant 1 : i64
    %f1 = func.call @field(%info, %k1) : (!llvm.ptr, i64) -> i64
    %w1 = arith.constant 1 : i64
    %a2 = func.call @t_expect_eq(%a1, %f1, %w1, %c2) : (i64, i64, i64, i64) -> i64
    %k2 = arith.constant 2 : i64
    %f2 = func.call @field(%info, %k2) : (!llvm.ptr, i64) -> i64
    %w2 = arith.constant 8000 : i64
    %a3 = func.call @t_expect_eq(%a2, %f2, %w2, %c2) : (i64, i64, i64, i64) -> i64
    %k3 = arith.constant 3 : i64
    %f3 = func.call @field(%info, %k3) : (!llvm.ptr, i64) -> i64
    %w3 = arith.constant 16 : i64
    %a4 = func.call @t_expect_eq(%a3, %f3, %w3, %c2) : (i64, i64, i64, i64) -> i64
    %k4 = arith.constant 4 : i64
    %f4 = func.call @field(%info, %k4) : (!llvm.ptr, i64) -> i64
    %w4 = arith.constant 16 : i64
    %a5 = func.call @t_expect_eq(%a4, %f4, %w4, %c2) : (i64, i64, i64, i64) -> i64
    %k5 = arith.constant 5 : i64
    %f5 = func.call @field(%info, %k5) : (!llvm.ptr, i64) -> i64
    %w5 = arith.constant 0 : i64
    %a6 = func.call @t_expect_eq(%a5, %f5, %w5, %c2) : (i64, i64, i64, i64) -> i64
    %k6 = arith.constant 6 : i64
    %f6 = func.call @field(%info, %k6) : (!llvm.ptr, i64) -> i64
    %w6 = arith.constant 44 : i64
    %a7 = func.call @t_expect_eq(%a6, %f6, %w6, %c2) : (i64, i64, i64, i64) -> i64
    %k7 = arith.constant 7 : i64
    %f7 = func.call @field(%info, %k7) : (!llvm.ptr, i64) -> i64
    %w7 = arith.constant 8 : i64
    %a8 = func.call @t_expect_eq(%a7, %f7, %w7, %c2) : (i64, i64, i64, i64) -> i64
    %k8 = arith.constant 8 : i64
    %f8 = func.call @field(%info, %k8) : (!llvm.ptr, i64) -> i64
    %w8 = arith.constant 2 : i64
    %a9 = func.call @t_expect_eq(%a8, %f8, %w8, %c2) : (i64, i64, i64, i64) -> i64
    %out = llvm.alloca %c9 x i16 : (i64) -> !llvm.ptr
    %n = llvm.call @wav_decode_s16(%buf, %info, %out, %c9) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    %wn = arith.constant 4 : i64
    %b0 = func.call @t_expect_eq(%a9, %n, %wn, %c3) : (i64, i64, i64, i64) -> i64
    %want = llvm.mlir.addressof @w_pcm16_s16 : !llvm.ptr
    %bytes = arith.constant 8 : i64
    %same = func.call @t_memeq(%out, %want, %bytes) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %c4 = arith.constant 4 : i64
    %b1 = func.call @t_expect(%b0, %same, %c4) : (i64, i1, i64) -> i64
    return %b1 : i64
  }

  func.func @test_wav_pcm8() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c9 = arith.constant 9 : i64
    %buf = llvm.mlir.addressof @w_pcm8 : !llvm.ptr
    %len = arith.constant 48 : i64
    %info = llvm.alloca %c9 x i64 : (i64) -> !llvm.ptr
    %r = llvm.call @wav_parse(%buf, %len, %info) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %a0 = func.call @t_expect_eq(%c0, %r, %c0, %c1) : (i64, i64, i64, i64) -> i64
    %k0 = arith.constant 0 : i64
    %f0 = func.call @field(%info, %k0) : (!llvm.ptr, i64) -> i64
    %w0 = arith.constant 1 : i64
    %a1 = func.call @t_expect_eq(%a0, %f0, %w0, %c2) : (i64, i64, i64, i64) -> i64
    %k1 = arith.constant 1 : i64
    %f1 = func.call @field(%info, %k1) : (!llvm.ptr, i64) -> i64
    %w1 = arith.constant 1 : i64
    %a2 = func.call @t_expect_eq(%a1, %f1, %w1, %c2) : (i64, i64, i64, i64) -> i64
    %k2 = arith.constant 2 : i64
    %f2 = func.call @field(%info, %k2) : (!llvm.ptr, i64) -> i64
    %w2 = arith.constant 8000 : i64
    %a3 = func.call @t_expect_eq(%a2, %f2, %w2, %c2) : (i64, i64, i64, i64) -> i64
    %k3 = arith.constant 3 : i64
    %f3 = func.call @field(%info, %k3) : (!llvm.ptr, i64) -> i64
    %w3 = arith.constant 8 : i64
    %a4 = func.call @t_expect_eq(%a3, %f3, %w3, %c2) : (i64, i64, i64, i64) -> i64
    %k4 = arith.constant 4 : i64
    %f4 = func.call @field(%info, %k4) : (!llvm.ptr, i64) -> i64
    %w4 = arith.constant 8 : i64
    %a5 = func.call @t_expect_eq(%a4, %f4, %w4, %c2) : (i64, i64, i64, i64) -> i64
    %k5 = arith.constant 5 : i64
    %f5 = func.call @field(%info, %k5) : (!llvm.ptr, i64) -> i64
    %w5 = arith.constant 0 : i64
    %a6 = func.call @t_expect_eq(%a5, %f5, %w5, %c2) : (i64, i64, i64, i64) -> i64
    %k6 = arith.constant 6 : i64
    %f6 = func.call @field(%info, %k6) : (!llvm.ptr, i64) -> i64
    %w6 = arith.constant 44 : i64
    %a7 = func.call @t_expect_eq(%a6, %f6, %w6, %c2) : (i64, i64, i64, i64) -> i64
    %k7 = arith.constant 7 : i64
    %f7 = func.call @field(%info, %k7) : (!llvm.ptr, i64) -> i64
    %w7 = arith.constant 4 : i64
    %a8 = func.call @t_expect_eq(%a7, %f7, %w7, %c2) : (i64, i64, i64, i64) -> i64
    %k8 = arith.constant 8 : i64
    %f8 = func.call @field(%info, %k8) : (!llvm.ptr, i64) -> i64
    %w8 = arith.constant 1 : i64
    %a9 = func.call @t_expect_eq(%a8, %f8, %w8, %c2) : (i64, i64, i64, i64) -> i64
    %out = llvm.alloca %c9 x i16 : (i64) -> !llvm.ptr
    %n = llvm.call @wav_decode_s16(%buf, %info, %out, %c9) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    %wn = arith.constant 4 : i64
    %b0 = func.call @t_expect_eq(%a9, %n, %wn, %c3) : (i64, i64, i64, i64) -> i64
    %want = llvm.mlir.addressof @w_pcm8_s16 : !llvm.ptr
    %bytes = arith.constant 8 : i64
    %same = func.call @t_memeq(%out, %want, %bytes) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %c4 = arith.constant 4 : i64
    %b1 = func.call @t_expect(%b0, %same, %c4) : (i64, i1, i64) -> i64
    return %b1 : i64
  }

  func.func @test_wav_pcm24() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c9 = arith.constant 9 : i64
    %buf = llvm.mlir.addressof @w_pcm24 : !llvm.ptr
    %len = arith.constant 53 : i64
    %info = llvm.alloca %c9 x i64 : (i64) -> !llvm.ptr
    %r = llvm.call @wav_parse(%buf, %len, %info) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %a0 = func.call @t_expect_eq(%c0, %r, %c0, %c1) : (i64, i64, i64, i64) -> i64
    %k0 = arith.constant 0 : i64
    %f0 = func.call @field(%info, %k0) : (!llvm.ptr, i64) -> i64
    %w0 = arith.constant 1 : i64
    %a1 = func.call @t_expect_eq(%a0, %f0, %w0, %c2) : (i64, i64, i64, i64) -> i64
    %k1 = arith.constant 1 : i64
    %f1 = func.call @field(%info, %k1) : (!llvm.ptr, i64) -> i64
    %w1 = arith.constant 1 : i64
    %a2 = func.call @t_expect_eq(%a1, %f1, %w1, %c2) : (i64, i64, i64, i64) -> i64
    %k2 = arith.constant 2 : i64
    %f2 = func.call @field(%info, %k2) : (!llvm.ptr, i64) -> i64
    %w2 = arith.constant 8000 : i64
    %a3 = func.call @t_expect_eq(%a2, %f2, %w2, %c2) : (i64, i64, i64, i64) -> i64
    %k3 = arith.constant 3 : i64
    %f3 = func.call @field(%info, %k3) : (!llvm.ptr, i64) -> i64
    %w3 = arith.constant 24 : i64
    %a4 = func.call @t_expect_eq(%a3, %f3, %w3, %c2) : (i64, i64, i64, i64) -> i64
    %k4 = arith.constant 4 : i64
    %f4 = func.call @field(%info, %k4) : (!llvm.ptr, i64) -> i64
    %w4 = arith.constant 24 : i64
    %a5 = func.call @t_expect_eq(%a4, %f4, %w4, %c2) : (i64, i64, i64, i64) -> i64
    %k5 = arith.constant 5 : i64
    %f5 = func.call @field(%info, %k5) : (!llvm.ptr, i64) -> i64
    %w5 = arith.constant 0 : i64
    %a6 = func.call @t_expect_eq(%a5, %f5, %w5, %c2) : (i64, i64, i64, i64) -> i64
    %k6 = arith.constant 6 : i64
    %f6 = func.call @field(%info, %k6) : (!llvm.ptr, i64) -> i64
    %w6 = arith.constant 44 : i64
    %a7 = func.call @t_expect_eq(%a6, %f6, %w6, %c2) : (i64, i64, i64, i64) -> i64
    %k7 = arith.constant 7 : i64
    %f7 = func.call @field(%info, %k7) : (!llvm.ptr, i64) -> i64
    %w7 = arith.constant 9 : i64
    %a8 = func.call @t_expect_eq(%a7, %f7, %w7, %c2) : (i64, i64, i64, i64) -> i64
    %k8 = arith.constant 8 : i64
    %f8 = func.call @field(%info, %k8) : (!llvm.ptr, i64) -> i64
    %w8 = arith.constant 3 : i64
    %a9 = func.call @t_expect_eq(%a8, %f8, %w8, %c2) : (i64, i64, i64, i64) -> i64
    %out = llvm.alloca %c9 x i16 : (i64) -> !llvm.ptr
    %n = llvm.call @wav_decode_s16(%buf, %info, %out, %c9) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    %wn = arith.constant 3 : i64
    %b0 = func.call @t_expect_eq(%a9, %n, %wn, %c3) : (i64, i64, i64, i64) -> i64
    %want = llvm.mlir.addressof @w_pcm24_s16 : !llvm.ptr
    %bytes = arith.constant 6 : i64
    %same = func.call @t_memeq(%out, %want, %bytes) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %c4 = arith.constant 4 : i64
    %b1 = func.call @t_expect(%b0, %same, %c4) : (i64, i1, i64) -> i64
    return %b1 : i64
  }

  func.func @test_wav_ext() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c9 = arith.constant 9 : i64
    %buf = llvm.mlir.addressof @w_ext : !llvm.ptr
    %len = arith.constant 76 : i64
    %info = llvm.alloca %c9 x i64 : (i64) -> !llvm.ptr
    %r = llvm.call @wav_parse(%buf, %len, %info) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %a0 = func.call @t_expect_eq(%c0, %r, %c0, %c1) : (i64, i64, i64, i64) -> i64
    %k0 = arith.constant 0 : i64
    %f0 = func.call @field(%info, %k0) : (!llvm.ptr, i64) -> i64
    %w0 = arith.constant 1 : i64
    %a1 = func.call @t_expect_eq(%a0, %f0, %w0, %c2) : (i64, i64, i64, i64) -> i64
    %k1 = arith.constant 1 : i64
    %f1 = func.call @field(%info, %k1) : (!llvm.ptr, i64) -> i64
    %w1 = arith.constant 2 : i64
    %a2 = func.call @t_expect_eq(%a1, %f1, %w1, %c2) : (i64, i64, i64, i64) -> i64
    %k2 = arith.constant 2 : i64
    %f2 = func.call @field(%info, %k2) : (!llvm.ptr, i64) -> i64
    %w2 = arith.constant 48000 : i64
    %a3 = func.call @t_expect_eq(%a2, %f2, %w2, %c2) : (i64, i64, i64, i64) -> i64
    %k3 = arith.constant 3 : i64
    %f3 = func.call @field(%info, %k3) : (!llvm.ptr, i64) -> i64
    %w3 = arith.constant 16 : i64
    %a4 = func.call @t_expect_eq(%a3, %f3, %w3, %c2) : (i64, i64, i64, i64) -> i64
    %k4 = arith.constant 4 : i64
    %f4 = func.call @field(%info, %k4) : (!llvm.ptr, i64) -> i64
    %w4 = arith.constant 16 : i64
    %a5 = func.call @t_expect_eq(%a4, %f4, %w4, %c2) : (i64, i64, i64, i64) -> i64
    %k5 = arith.constant 5 : i64
    %f5 = func.call @field(%info, %k5) : (!llvm.ptr, i64) -> i64
    %w5 = arith.constant 3 : i64
    %a6 = func.call @t_expect_eq(%a5, %f5, %w5, %c2) : (i64, i64, i64, i64) -> i64
    %k6 = arith.constant 6 : i64
    %f6 = func.call @field(%info, %k6) : (!llvm.ptr, i64) -> i64
    %w6 = arith.constant 68 : i64
    %a7 = func.call @t_expect_eq(%a6, %f6, %w6, %c2) : (i64, i64, i64, i64) -> i64
    %k7 = arith.constant 7 : i64
    %f7 = func.call @field(%info, %k7) : (!llvm.ptr, i64) -> i64
    %w7 = arith.constant 8 : i64
    %a8 = func.call @t_expect_eq(%a7, %f7, %w7, %c2) : (i64, i64, i64, i64) -> i64
    %k8 = arith.constant 8 : i64
    %f8 = func.call @field(%info, %k8) : (!llvm.ptr, i64) -> i64
    %w8 = arith.constant 4 : i64
    %a9 = func.call @t_expect_eq(%a8, %f8, %w8, %c2) : (i64, i64, i64, i64) -> i64
    %out = llvm.alloca %c9 x i16 : (i64) -> !llvm.ptr
    %n = llvm.call @wav_decode_s16(%buf, %info, %out, %c9) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    %wn = arith.constant 4 : i64
    %b0 = func.call @t_expect_eq(%a9, %n, %wn, %c3) : (i64, i64, i64, i64) -> i64
    %want = llvm.mlir.addressof @w_ext_s16 : !llvm.ptr
    %bytes = arith.constant 8 : i64
    %same = func.call @t_memeq(%out, %want, %bytes) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %c4 = arith.constant 4 : i64
    %b1 = func.call @t_expect(%b0, %same, %c4) : (i64, i1, i64) -> i64
    return %b1 : i64
  }

  func.func @test_wav_mulaw() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c9 = arith.constant 9 : i64
    %buf = llvm.mlir.addressof @w_mulaw : !llvm.ptr
    %len = arith.constant 47 : i64
    %info = llvm.alloca %c9 x i64 : (i64) -> !llvm.ptr
    %r = llvm.call @wav_parse(%buf, %len, %info) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %a0 = func.call @t_expect_eq(%c0, %r, %c0, %c1) : (i64, i64, i64, i64) -> i64
    %k0 = arith.constant 0 : i64
    %f0 = func.call @field(%info, %k0) : (!llvm.ptr, i64) -> i64
    %w0 = arith.constant 7 : i64
    %a1 = func.call @t_expect_eq(%a0, %f0, %w0, %c2) : (i64, i64, i64, i64) -> i64
    %k1 = arith.constant 1 : i64
    %f1 = func.call @field(%info, %k1) : (!llvm.ptr, i64) -> i64
    %w1 = arith.constant 1 : i64
    %a2 = func.call @t_expect_eq(%a1, %f1, %w1, %c2) : (i64, i64, i64, i64) -> i64
    %k2 = arith.constant 2 : i64
    %f2 = func.call @field(%info, %k2) : (!llvm.ptr, i64) -> i64
    %w2 = arith.constant 8000 : i64
    %a3 = func.call @t_expect_eq(%a2, %f2, %w2, %c2) : (i64, i64, i64, i64) -> i64
    %k3 = arith.constant 3 : i64
    %f3 = func.call @field(%info, %k3) : (!llvm.ptr, i64) -> i64
    %w3 = arith.constant 8 : i64
    %a4 = func.call @t_expect_eq(%a3, %f3, %w3, %c2) : (i64, i64, i64, i64) -> i64
    %k4 = arith.constant 4 : i64
    %f4 = func.call @field(%info, %k4) : (!llvm.ptr, i64) -> i64
    %w4 = arith.constant 8 : i64
    %a5 = func.call @t_expect_eq(%a4, %f4, %w4, %c2) : (i64, i64, i64, i64) -> i64
    %k5 = arith.constant 5 : i64
    %f5 = func.call @field(%info, %k5) : (!llvm.ptr, i64) -> i64
    %w5 = arith.constant 0 : i64
    %a6 = func.call @t_expect_eq(%a5, %f5, %w5, %c2) : (i64, i64, i64, i64) -> i64
    %k6 = arith.constant 6 : i64
    %f6 = func.call @field(%info, %k6) : (!llvm.ptr, i64) -> i64
    %w6 = arith.constant 44 : i64
    %a7 = func.call @t_expect_eq(%a6, %f6, %w6, %c2) : (i64, i64, i64, i64) -> i64
    %k7 = arith.constant 7 : i64
    %f7 = func.call @field(%info, %k7) : (!llvm.ptr, i64) -> i64
    %w7 = arith.constant 3 : i64
    %a8 = func.call @t_expect_eq(%a7, %f7, %w7, %c2) : (i64, i64, i64, i64) -> i64
    %k8 = arith.constant 8 : i64
    %f8 = func.call @field(%info, %k8) : (!llvm.ptr, i64) -> i64
    %w8 = arith.constant 1 : i64
    %a9 = func.call @t_expect_eq(%a8, %f8, %w8, %c2) : (i64, i64, i64, i64) -> i64
    %out = llvm.alloca %c9 x i16 : (i64) -> !llvm.ptr
    %n = llvm.call @wav_decode_s16(%buf, %info, %out, %c9) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    %wn = arith.constant 0 : i64
    %b0 = func.call @t_expect_eq(%a9, %n, %wn, %c3) : (i64, i64, i64, i64) -> i64
    return %b0 : i64
  }

  func.func @test_wav_alaw() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c9 = arith.constant 9 : i64
    %buf = llvm.mlir.addressof @w_alaw : !llvm.ptr
    %len = arith.constant 48 : i64
    %info = llvm.alloca %c9 x i64 : (i64) -> !llvm.ptr
    %r = llvm.call @wav_parse(%buf, %len, %info) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %a0 = func.call @t_expect_eq(%c0, %r, %c0, %c1) : (i64, i64, i64, i64) -> i64
    %k0 = arith.constant 0 : i64
    %f0 = func.call @field(%info, %k0) : (!llvm.ptr, i64) -> i64
    %w0 = arith.constant 6 : i64
    %a1 = func.call @t_expect_eq(%a0, %f0, %w0, %c2) : (i64, i64, i64, i64) -> i64
    %k1 = arith.constant 1 : i64
    %f1 = func.call @field(%info, %k1) : (!llvm.ptr, i64) -> i64
    %w1 = arith.constant 2 : i64
    %a2 = func.call @t_expect_eq(%a1, %f1, %w1, %c2) : (i64, i64, i64, i64) -> i64
    %k2 = arith.constant 2 : i64
    %f2 = func.call @field(%info, %k2) : (!llvm.ptr, i64) -> i64
    %w2 = arith.constant 8000 : i64
    %a3 = func.call @t_expect_eq(%a2, %f2, %w2, %c2) : (i64, i64, i64, i64) -> i64
    %k3 = arith.constant 3 : i64
    %f3 = func.call @field(%info, %k3) : (!llvm.ptr, i64) -> i64
    %w3 = arith.constant 8 : i64
    %a4 = func.call @t_expect_eq(%a3, %f3, %w3, %c2) : (i64, i64, i64, i64) -> i64
    %k4 = arith.constant 4 : i64
    %f4 = func.call @field(%info, %k4) : (!llvm.ptr, i64) -> i64
    %w4 = arith.constant 8 : i64
    %a5 = func.call @t_expect_eq(%a4, %f4, %w4, %c2) : (i64, i64, i64, i64) -> i64
    %k5 = arith.constant 5 : i64
    %f5 = func.call @field(%info, %k5) : (!llvm.ptr, i64) -> i64
    %w5 = arith.constant 0 : i64
    %a6 = func.call @t_expect_eq(%a5, %f5, %w5, %c2) : (i64, i64, i64, i64) -> i64
    %k6 = arith.constant 6 : i64
    %f6 = func.call @field(%info, %k6) : (!llvm.ptr, i64) -> i64
    %w6 = arith.constant 44 : i64
    %a7 = func.call @t_expect_eq(%a6, %f6, %w6, %c2) : (i64, i64, i64, i64) -> i64
    %k7 = arith.constant 7 : i64
    %f7 = func.call @field(%info, %k7) : (!llvm.ptr, i64) -> i64
    %w7 = arith.constant 4 : i64
    %a8 = func.call @t_expect_eq(%a7, %f7, %w7, %c2) : (i64, i64, i64, i64) -> i64
    %k8 = arith.constant 8 : i64
    %f8 = func.call @field(%info, %k8) : (!llvm.ptr, i64) -> i64
    %w8 = arith.constant 2 : i64
    %a9 = func.call @t_expect_eq(%a8, %f8, %w8, %c2) : (i64, i64, i64, i64) -> i64
    %out = llvm.alloca %c9 x i16 : (i64) -> !llvm.ptr
    %n = llvm.call @wav_decode_s16(%buf, %info, %out, %c9) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    %wn = arith.constant 0 : i64
    %b0 = func.call @t_expect_eq(%a9, %n, %wn, %c3) : (i64, i64, i64, i64) -> i64
    return %b0 : i64
  }

  func.func @test_wav_ima() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c9 = arith.constant 9 : i64
    %buf = llvm.mlir.addressof @w_ima : !llvm.ptr
    %len = arith.constant 64 : i64
    %info = llvm.alloca %c9 x i64 : (i64) -> !llvm.ptr
    %r = llvm.call @wav_parse(%buf, %len, %info) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %a0 = func.call @t_expect_eq(%c0, %r, %c0, %c1) : (i64, i64, i64, i64) -> i64
    %k0 = arith.constant 0 : i64
    %f0 = func.call @field(%info, %k0) : (!llvm.ptr, i64) -> i64
    %w0 = arith.constant 17 : i64
    %a1 = func.call @t_expect_eq(%a0, %f0, %w0, %c2) : (i64, i64, i64, i64) -> i64
    %k1 = arith.constant 1 : i64
    %f1 = func.call @field(%info, %k1) : (!llvm.ptr, i64) -> i64
    %w1 = arith.constant 2 : i64
    %a2 = func.call @t_expect_eq(%a1, %f1, %w1, %c2) : (i64, i64, i64, i64) -> i64
    %k2 = arith.constant 2 : i64
    %f2 = func.call @field(%info, %k2) : (!llvm.ptr, i64) -> i64
    %w2 = arith.constant 8000 : i64
    %a3 = func.call @t_expect_eq(%a2, %f2, %w2, %c2) : (i64, i64, i64, i64) -> i64
    %k3 = arith.constant 3 : i64
    %f3 = func.call @field(%info, %k3) : (!llvm.ptr, i64) -> i64
    %w3 = arith.constant 4 : i64
    %a4 = func.call @t_expect_eq(%a3, %f3, %w3, %c2) : (i64, i64, i64, i64) -> i64
    %k4 = arith.constant 4 : i64
    %f4 = func.call @field(%info, %k4) : (!llvm.ptr, i64) -> i64
    %w4 = arith.constant 4 : i64
    %a5 = func.call @t_expect_eq(%a4, %f4, %w4, %c2) : (i64, i64, i64, i64) -> i64
    %k5 = arith.constant 5 : i64
    %f5 = func.call @field(%info, %k5) : (!llvm.ptr, i64) -> i64
    %w5 = arith.constant 0 : i64
    %a6 = func.call @t_expect_eq(%a5, %f5, %w5, %c2) : (i64, i64, i64, i64) -> i64
    %k6 = arith.constant 6 : i64
    %f6 = func.call @field(%info, %k6) : (!llvm.ptr, i64) -> i64
    %w6 = arith.constant 48 : i64
    %a7 = func.call @t_expect_eq(%a6, %f6, %w6, %c2) : (i64, i64, i64, i64) -> i64
    %k7 = arith.constant 7 : i64
    %f7 = func.call @field(%info, %k7) : (!llvm.ptr, i64) -> i64
    %w7 = arith.constant 16 : i64
    %a8 = func.call @t_expect_eq(%a7, %f7, %w7, %c2) : (i64, i64, i64, i64) -> i64
    %k8 = arith.constant 8 : i64
    %f8 = func.call @field(%info, %k8) : (!llvm.ptr, i64) -> i64
    %w8 = arith.constant 16 : i64
    %a9 = func.call @t_expect_eq(%a8, %f8, %w8, %c2) : (i64, i64, i64, i64) -> i64
    %out = llvm.alloca %c9 x i16 : (i64) -> !llvm.ptr
    %n = llvm.call @wav_decode_s16(%buf, %info, %out, %c9) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    %wn = arith.constant 0 : i64
    %b0 = func.call @t_expect_eq(%a9, %n, %wn, %c3) : (i64, i64, i64, i64) -> i64
    return %b0 : i64
  }

  func.func @test_wav_reject() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c9 = arith.constant 9 : i64
    %cm1 = arith.constant -1 : i64
    %info = llvm.alloca %c9 x i64 : (i64) -> !llvm.ptr
    %b0 = llvm.mlir.addressof @w_bigchunk : !llvm.ptr
    %l0 = arith.constant 52 : i64
    %r0 = llvm.call @wav_parse(%b0, %l0, %info) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %k0 = arith.constant 1 : i64
    %a0 = func.call @t_expect_eq(%c0, %r0, %cm1, %k0) : (i64, i64, i64, i64) -> i64
    %b1 = llvm.mlir.addressof @w_short : !llvm.ptr
    %l1 = arith.constant 42 : i64
    %r1 = llvm.call @wav_parse(%b1, %l1, %info) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %k1 = arith.constant 2 : i64
    %a1 = func.call @t_expect_eq(%a0, %r1, %cm1, %k1) : (i64, i64, i64, i64) -> i64
    %b2 = llvm.mlir.addressof @w_imaalign : !llvm.ptr
    %l2 = arith.constant 59 : i64
    %r2 = llvm.call @wav_parse(%b2, %l2, %info) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %k2 = arith.constant 3 : i64
    %a2 = func.call @t_expect_eq(%a1, %r2, %cm1, %k2) : (i64, i64, i64, i64) -> i64
    %b3 = llvm.mlir.addressof @w_law16 : !llvm.ptr
    %l3 = arith.constant 48 : i64
    %r3 = llvm.call @wav_parse(%b3, %l3, %info) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %k3 = arith.constant 4 : i64
    %a3 = func.call @t_expect_eq(%a2, %r3, %cm1, %k3) : (i64, i64, i64, i64) -> i64
    %b4 = llvm.mlir.addressof @w_tag3 : !llvm.ptr
    %l4 = arith.constant 48 : i64
    %r4 = llvm.call @wav_parse(%b4, %l4, %info) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %k4 = arith.constant 5 : i64
    %a4 = func.call @t_expect_eq(%a3, %r4, %cm1, %k4) : (i64, i64, i64, i64) -> i64
    return %a4 : i64
  }

  func.func @test_wav_encode() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c16 = arith.constant 16 : i64
    %c51 = arith.constant 51 : i64
    %c52 = arith.constant 52 : i64
    %c64 = arith.constant 64 : i64
    %c8000 = arith.constant 8000 : i64
    %cm1 = arith.constant -1 : i64
    %buf = llvm.alloca %c64 x i8 : (i64) -> !llvm.ptr
    %src = llvm.mlir.addressof @w_pcm16_s16 : !llvm.ptr
    %want = llvm.mlir.addressof @w_pcm16 : !llvm.ptr
    %n = llvm.call @wav_encode_s16(%buf, %c64, %c1, %c8000, %c16, %src, %c4) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
    %a = func.call @t_expect_eq(%c0, %n, %c52, %c1) : (i64, i64, i64, i64) -> i64
    %same = func.call @t_memeq(%buf, %want, %c52) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %b = func.call @t_expect(%a, %same, %c2) : (i64, i1, i64) -> i64
    %short = llvm.call @wav_encode_s16(%buf, %c51, %c1, %c8000, %c16, %src, %c4) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
    %c = func.call @t_expect_eq(%b, %short, %cm1, %c3) : (i64, i64, i64, i64) -> i64
    %three = llvm.call @wav_encode_s16(%buf, %c64, %c3, %c8000, %c16, %src, %c3) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
    %d = func.call @t_expect_eq(%c, %three, %cm1, %c4) : (i64, i64, i64, i64) -> i64
    return %d : i64
  }

  llvm.mlir.global internal constant @w_enc_src(dense<[1, -2, 300, -400, 5000, -32768]> : tensor<6xi16>) : !llvm.array<6 x i16>
  llvm.mlir.global internal constant @w_enc_mulaw("RIFF8\00\00\00WAVEfmt\20\12\00\00\00\07\00\02\00\40\1F\00\00\80\3E\00\00\02\00\08\00\00\00fact\04\00\00\00\03\00\00\00data\06\00\00\00\FF\7F\E4\5F\AB\00")
  llvm.mlir.global internal constant @w_enc_alaw("RIFF8\00\00\00WAVEfmt\20\12\00\00\00\06\00\01\00\40\1F\00\00\40\1F\00\00\01\00\08\00\00\00fact\04\00\00\00\05\00\00\00data\05\00\00\00\D5U\C7M\86\00")

  func.func @test_wav_encode_law() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %c12 = arith.constant 12 : i64
    %c63 = arith.constant 63 : i64
    %c64 = arith.constant 64 : i64
    %c100 = arith.constant 100 : i64
    %c8000 = arith.constant 8000 : i64
    %einval = arith.constant -22 : i64
    %enospc = arith.constant -28 : i64
    %buf = llvm.alloca %c64 x i8 : (i64) -> !llvm.ptr
    %info = llvm.alloca %c9 x i64 : (i64) -> !llvm.ptr
    %src = llvm.mlir.addressof @w_enc_src : !llvm.ptr
    %wmu = llvm.mlir.addressof @w_enc_mulaw : !llvm.ptr
    %wa = llvm.mlir.addressof @w_enc_alaw : !llvm.ptr
    %n1 = llvm.call @wav_encode_g711(%src, %c3, %c2, %c8000, %c0, %buf, %c64) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
    %a1 = func.call @t_expect_eq(%c0, %n1, %c64, %c1) : (i64, i64, i64, i64) -> i64
    %s1 = func.call @t_memeq(%buf, %wmu, %c64) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a2 = func.call @t_expect(%a1, %s1, %c2) : (i64, i1, i64) -> i64
    %p1 = llvm.call @wav_parse(%buf, %c64, %info) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %f1 = llvm.load %info : !llvm.ptr -> i64
    %a3 = func.call @t_expect_eq(%a2, %p1, %c0, %c3) : (i64, i64, i64, i64) -> i64
    %a4 = func.call @t_expect_eq(%a3, %f1, %c7, %c4) : (i64, i64, i64, i64) -> i64
    %n2 = llvm.call @wav_encode_g711(%src, %c5, %c1, %c8000, %c1, %buf, %c64) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
    %a5 = func.call @t_expect_eq(%a4, %n2, %c64, %c5) : (i64, i64, i64, i64) -> i64
    %s2 = func.call @t_memeq(%buf, %wa, %c64) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a6 = func.call @t_expect(%a5, %s2, %c6) : (i64, i1, i64) -> i64
    %p2 = llvm.call @wav_parse(%buf, %c64, %info) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %f2 = llvm.load %info : !llvm.ptr -> i64
    %ok2 = arith.cmpi eq, %p2, %c0 : i64
    %is6 = arith.cmpi eq, %f2, %c6 : i64
    %k2 = arith.andi %ok2, %is6 : i1
    %a7 = func.call @t_expect(%a6, %k2, %c7) : (i64, i1, i64) -> i64
    %e1 = llvm.call @wav_encode_g711(%src, %c3, %c0, %c8000, %c0, %buf, %c64) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
    %e2 = llvm.call @wav_encode_g711(%src, %c3, %c2, %c8000, %c2, %buf, %c64) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
    %e3 = llvm.call @wav_encode_g711(%src, %c3, %c2, %c0, %c0, %buf, %c64) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
    %e12 = arith.cmpi eq, %e1, %e2 : i64
    %e23 = arith.cmpi eq, %e2, %e3 : i64
    %ein = arith.cmpi eq, %e3, %einval : i64
    %k3a = arith.andi %e12, %e23 : i1
    %k3 = arith.andi %k3a, %ein : i1
    %a8 = func.call @t_expect(%a7, %k3, %c8) : (i64, i1, i64) -> i64
    %e4 = llvm.call @wav_encode_g711(%src, %c3, %c2, %c8000, %c0, %buf, %c63) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
    %a9 = func.call @t_expect_eq(%a8, %e4, %enospc, %c9) : (i64, i64, i64, i64) -> i64
    // Stereo IMA blocks need align = 8 + 8k; 100 is not.
    %e5 = llvm.call @wav_encode_ima(%src, %c3, %c2, %c8000, %c100, %buf, %c64) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
    %a10 = func.call @t_expect_eq(%a9, %e5, %einval, %c10) : (i64, i64, i64, i64) -> i64
    // Default 512-byte blocks do not fit in 64 bytes.
    %e6 = llvm.call @wav_encode_ima(%src, %c3, %c2, %c8000, %c0, %buf, %c64) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
    %a11 = func.call @t_expect_eq(%a10, %e6, %enospc, %c11) : (i64, i64, i64, i64) -> i64
    return %a11 : i64
  }
}
