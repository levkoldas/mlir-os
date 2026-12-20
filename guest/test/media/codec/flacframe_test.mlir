// media/codec/flacframe: CRCs and frame headers (RFC 9639 section 9.1).
//
// test_flac_crc: the CRC-8 and CRC-16 check values of "123456789" (0xF4,
// 0xFEE8; CRC catalogue CRC-8/SMBUS and CRC-16/UMTS), the CRC-16 also
// continued across a split of the input (the 8-byte slicing path and the
// byte tail both run).
// test_flacframe: the first frame header of the odd16_b1000 decoder fixture
// (flacenc fixtures: tools/audenc_check.py --fixtures; FF F8 7D 88 00
// 03 E7 2B 11 D5: block size code 7 with 999 after the number, rate code
// 13 with 11025 Hz, left/side, 16 bits, frame 0) through
// flac_frame_header and flac_parse_frame; a synthetic header with a 2-byte
// coded number (1000 = CF A8), block size code 6 (99 + 1) and rate code 12
// (48 kHz), its CRC-8 0x3A computed by the CRC-8 above; and both headers
// with a flipped CRC-8 byte, a set reserved bit and a reserved block size
// code (all -EBADMSG / -1).  Returns 0 or the number of the first failed
// check.
// test_flacframe_channels: a frame of 8 CONSTANT subframes (assignment 7,
// 16 blocks of 16 bits, value 0x1234) decodes against an 8-channel stream
// and is refused with -EBADMSG against a mono one, its mono buffer
// (followed by a canary) untouched: the channel count is checked before
// any sample is written (the decoder used to write all 8 channels past a
// buffer sized from STREAMINFO).  A coded number whose first byte is 0xFF
// (no valid UTF-8-style length) is -EBADMSG even when 63 continuation
// bytes and a matching CRC-8 follow.
module {
  llvm.func @flac_crc8(!llvm.ptr, i64) -> i64
  llvm.func @flac_crc16(i64, !llvm.ptr, i64) -> i64
  llvm.func @flac_frame_header(!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
  llvm.func @flac_parse_frame(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @flac_frame_decode(!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  func.func private @t_memeq(!llvm.ptr, !llvm.ptr, i64) -> i1

  llvm.mlir.global internal constant @check("123456789")
  llvm.mlir.global internal constant @odd_hdr("\FF\F8\7D\88\00\03\E7\2B\11\D5\4E\07")
  llvm.mlir.global internal constant @odd_want(dense<[0, 1000, 11025, 2, 16, 0, 8]> : tensor<7xi64>) : !llvm.array<7 x i64>
  llvm.mlir.global internal constant @odd_info(dense<[0, 1000, 11025, 2, 16]> : tensor<5xi64>) : !llvm.array<5 x i64>
  llvm.mlir.global internal constant @syn_hdr("\FF\F8\6C\18\CF\A8\63\30\3A\00")
  llvm.mlir.global internal constant @ch8_frame("\FF\F8\69\78\00\0F\57\00\12\34\00\12\34\00\12\34\00\12\34\00\12\34\00\12\34\00\12\34\00\12\34\30\8B")
  llvm.mlir.global internal constant @ff_number("\FF\F8\69\18\FF\80\80\80\80\80\80\80\80\80\80\80\80\80\80\80\80\80\80\80\80\80\80\80\80\80\80\80\80\80\80\80\80\80\80\80\80\80\80\80\80\80\80\80\80\80\80\80\80\80\80\80\80\80\80\80\80\80\80\80\80\80\80\80\0F\50")
  llvm.mlir.global internal constant @syn_want(dense<[0, 100, 48000, 2, 16, 1000, 1]> : tensor<7xi64>) : !llvm.array<7 x i64>

  func.func @test_flac_crc() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c9 = arith.constant 9 : i64
    %x_f4 = arith.constant 244 : i64
    %x_fee8 = arith.constant 65256 : i64
    %s = llvm.mlir.addressof @check : !llvm.ptr
    %c8v = llvm.call @flac_crc8(%s, %c9) : (!llvm.ptr, i64) -> i64
    %r1 = func.call @t_expect_eq(%c0, %c8v, %x_f4, %c1) : (i64, i64, i64, i64) -> i64
    %c16v = llvm.call @flac_crc16(%c0, %s, %c9) : (i64, !llvm.ptr, i64) -> i64
    %r2 = func.call @t_expect_eq(%r1, %c16v, %x_fee8, %c2) : (i64, i64, i64, i64) -> i64
    %h = llvm.call @flac_crc16(%c0, %s, %c4) : (i64, !llvm.ptr, i64) -> i64
    %s4 = llvm.getelementptr %s[4] : (!llvm.ptr) -> !llvm.ptr, i8
    %t = llvm.call @flac_crc16(%h, %s4, %c5) : (i64, !llvm.ptr, i64) -> i64
    %r3 = func.call @t_expect_eq(%r2, %t, %x_fee8, %c3) : (i64, i64, i64, i64) -> i64
    return %r3 : i64
  }

  func.func @test_flacframe() -> i64 attributes {test.pure} {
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
    %c13 = arith.constant 13 : i64
    %c40 = arith.constant 40 : i64
    %c56 = arith.constant 56 : i64
    %m1 = arith.constant -1 : i64
    %ebadmsg = arith.constant -74 : i64
    %hdr = llvm.alloca %c1 x !llvm.array<7 x i64> : (i64) -> !llvm.ptr
    %info = llvm.alloca %c1 x !llvm.array<5 x i64> : (i64) -> !llvm.ptr
    %buf = llvm.alloca %c12 x i8 : (i64) -> !llvm.ptr
    %odd = llvm.mlir.addressof @odd_hdr : !llvm.ptr
    %oddw = llvm.mlir.addressof @odd_want : !llvm.ptr
    %oddi = llvm.mlir.addressof @odd_info : !llvm.ptr
    %syn = llvm.mlir.addressof @syn_hdr : !llvm.ptr
    %synw = llvm.mlir.addressof @syn_want : !llvm.ptr
    %n1 = llvm.call @flac_frame_header(%odd, %c12, %c0, %c0, %hdr) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    %r1 = func.call @t_expect_eq(%c0, %n1, %c10, %c1) : (i64, i64, i64, i64) -> i64
    %e1 = func.call @t_memeq(%hdr, %oddw, %c56) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %r2 = func.call @t_expect(%r1, %e1, %c2) : (i64, i1, i64) -> i64
    %n2 = llvm.call @flac_parse_frame(%odd, %c12, %info) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %r3 = func.call @t_expect_eq(%r2, %n2, %c5, %c3) : (i64, i64, i64, i64) -> i64
    %e2 = func.call @t_memeq(%info, %oddi, %c40) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %r4 = func.call @t_expect(%r3, %e2, %c4) : (i64, i1, i64) -> i64
    %n3 = llvm.call @flac_frame_header(%syn, %c10, %c0, %c0, %hdr) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    %r5 = func.call @t_expect_eq(%r4, %n3, %c9, %c5) : (i64, i64, i64, i64) -> i64
    %e3 = func.call @t_memeq(%hdr, %synw, %c56) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %r6 = func.call @t_expect(%r5, %e3, %c6) : (i64, i1, i64) -> i64
    // Flipped CRC-8.
    %cp1 = llvm.call @memcpy(%buf, %odd, %c12) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %b9 = llvm.getelementptr %buf[9] : (!llvm.ptr) -> !llvm.ptr, i8
    %x = arith.constant 84 : i8
    llvm.store %x, %b9 : i8, !llvm.ptr
    %n4 = llvm.call @flac_frame_header(%buf, %c12, %c0, %c0, %hdr) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    %r7 = func.call @t_expect_eq(%r6, %n4, %ebadmsg, %c7) : (i64, i64, i64, i64) -> i64
    %n5 = llvm.call @flac_parse_frame(%buf, %c12, %info) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %r8 = func.call @t_expect_eq(%r7, %n5, %m1, %c8) : (i64, i64, i64, i64) -> i64
    // Reserved bit after the sync code (0xFA).
    %cp2 = llvm.call @memcpy(%buf, %odd, %c12) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %b1 = llvm.getelementptr %buf[1] : (!llvm.ptr) -> !llvm.ptr, i8
    %fa = arith.constant -6 : i8
    llvm.store %fa, %b1 : i8, !llvm.ptr
    %n6 = llvm.call @flac_frame_header(%buf, %c12, %c0, %c0, %hdr) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    %r9 = func.call @t_expect_eq(%r8, %n6, %ebadmsg, %c9) : (i64, i64, i64, i64) -> i64
    // Reserved block size code 0.
    %cp3 = llvm.call @memcpy(%buf, %syn, %c10) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %b2 = llvm.getelementptr %buf[2] : (!llvm.ptr) -> !llvm.ptr, i8
    %z = arith.constant 12 : i8
    llvm.store %z, %b2 : i8, !llvm.ptr
    %n7 = llvm.call @flac_frame_header(%buf, %c10, %c0, %c0, %hdr) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    %r10 = func.call @t_expect_eq(%r9, %n7, %ebadmsg, %c10) : (i64, i64, i64, i64) -> i64
    // Truncated before the CRC-8 byte.
    %n8 = llvm.call @flac_frame_header(%syn, %c8, %c0, %c0, %hdr) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    %r11 = func.call @t_expect_eq(%r10, %n8, %ebadmsg, %c11) : (i64, i64, i64, i64) -> i64
    return %r11 : i64
  }

  func.func @test_flacframe_channels() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %c33 = arith.constant 33 : i64
    %c70 = arith.constant 70 : i64
    %c128 = arith.constant 128 : i64
    %c4660 = arith.constant 4660 : i64
    %canary = arith.constant -6067004223159161907 : i64
    %ebadmsg = arith.constant -74 : i64
    %hdr = llvm.alloca %c1 x !llvm.array<7 x i64> : (i64) -> !llvm.ptr
    %out = llvm.alloca %c128 x i64 : (i64) -> !llvm.ptr
    %fr = llvm.mlir.addressof @ch8_frame : !llvm.ptr
    // 8 channels against an 8-channel stream: every sample 0x1234.
    %n1 = llvm.call @flac_frame_decode(%fr, %c33, %c0, %c16, %c8, %out, %c16, %hdr) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %r1 = func.call @t_expect_eq(%c0, %n1, %c33, %c1) : (i64, i64, i64, i64) -> i64
    %bad = scf.for %i = %c0 to %c128 step %c1 iter_args(%b = %c0) -> (i64) : i64 {
      %p = llvm.getelementptr %out[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %v = llvm.load %p : !llvm.ptr -> i64
      %ne = arith.cmpi ne, %v, %c4660 : i64
      %one = arith.extui %ne : i1 to i64
      %nb = arith.addi %b, %one : i64
      scf.yield %nb : i64
    }
    %r2 = func.call @t_expect_eq(%r1, %bad, %c0, %c2) : (i64, i64, i64, i64) -> i64
    // Against a mono stream: refused, nothing past one channel written.
    scf.for %i = %c0 to %c32 step %c1 : i64 {
      %p = llvm.getelementptr %out[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %canary, %p : i64, !llvm.ptr
    }
    %n2 = llvm.call @flac_frame_decode(%fr, %c33, %c0, %c16, %c1, %out, %c16, %hdr) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %r3 = func.call @t_expect_eq(%r2, %n2, %ebadmsg, %c3) : (i64, i64, i64, i64) -> i64
    %hit = scf.for %i = %c0 to %c32 step %c1 iter_args(%b = %c0) -> (i64) : i64 {
      %p = llvm.getelementptr %out[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %v = llvm.load %p : !llvm.ptr -> i64
      %ne = arith.cmpi ne, %v, %canary : i64
      %one = arith.extui %ne : i1 to i64
      %nb = arith.addi %b, %one : i64
      scf.yield %nb : i64
    }
    %r4 = func.call @t_expect_eq(%r3, %hit, %c0, %c4) : (i64, i64, i64, i64) -> i64
    %ff = llvm.mlir.addressof @ff_number : !llvm.ptr
    %n3 = llvm.call @flac_frame_header(%ff, %c70, %c0, %c16, %hdr) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    %r5 = func.call @t_expect_eq(%r4, %n3, %ebadmsg, %c5) : (i64, i64, i64, i64) -> i64
    return %r5 : i64
  }
}
