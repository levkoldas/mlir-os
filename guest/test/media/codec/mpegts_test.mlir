// media/codec/mpegts: packet header and adaptation-field PCR parsing.
// Returns 0 or the number of the first failed check.
module {
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @mpegts_parse(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @mpegts_parse_adaptation(!llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  func.func private @t_memeq(!llvm.ptr, !llvm.ptr, i64) -> i1

  // Packet buffers: a header prefix copied over 188 zero bytes.
  llvm.mlir.global internal @mp_packet(dense<0> : tensor<188xi8>) : !llvm.array<188 x i8>
  llvm.mlir.global internal @mp_adapt_packet(dense<0> : tensor<188xi8>) : !llvm.array<188 x i8>
  // PID 0x100 with payload_unit_start, payload only, counter 0.
  llvm.mlir.global internal constant @mp_head("G\41\00\10")
  llvm.mlir.global internal constant @mp_expect(dense<[256, 1, 1, 0]> : tensor<4xi64>) : !llvm.array<4 x i64>
  // Adaptation field + payload, length 7, PCR_flag, PCR bytes
  // 09 1A 2B 3C 7E 7B (ISO/IEC 13818-1 2.4.3.5: 33-bit base, 6 reserved
  // one bits, 9-bit extension): base 0x12345678, extension 123.
  llvm.mlir.global internal constant @mp_adapt_head("G\41\000\07\10\09\1A\2B\3C\7E\7B")
  llvm.mlir.global internal constant @mp_adapt_expect(dense<[16, 305419896, 123]> : tensor<3xi64>) : !llvm.array<3 x i64>

  func.func @test_mpegts() -> i64 attributes {test.pure} {
    %one = arith.constant 1 : i32
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c12 = arith.constant 12 : i64
    %c24 = arith.constant 24 : i64
    %c32 = arith.constant 32 : i64
    %c188 = arith.constant 188 : i64
    %pkt = llvm.mlir.addressof @mp_packet : !llvm.ptr
    %apkt = llvm.mlir.addressof @mp_adapt_packet : !llvm.ptr
    %head = llvm.mlir.addressof @mp_head : !llvm.ptr
    %ahead = llvm.mlir.addressof @mp_adapt_head : !llvm.ptr
    %0 = llvm.call @memcpy(%pkt, %head, %c4) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %1 = llvm.call @memcpy(%apkt, %ahead, %c12) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %aout = llvm.alloca %one x !llvm.array<3 x i64> : (i32) -> !llvm.ptr
    %ra = llvm.call @mpegts_parse_adaptation(%apkt, %c188, %aout) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %a1 = func.call @t_expect_eq(%c0, %ra, %c3, %c1) : (i64, i64, i64, i64) -> i64
    %awant = llvm.mlir.addressof @mp_adapt_expect : !llvm.ptr
    %asame = func.call @t_memeq(%aout, %awant, %c24) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a2 = func.call @t_expect(%a1, %asame, %c2) : (i64, i1, i64) -> i64
    %out = llvm.alloca %one x !llvm.array<4 x i64> : (i32) -> !llvm.ptr
    %r = llvm.call @mpegts_parse(%pkt, %c188, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %a3 = func.call @t_expect_eq(%a2, %r, %c4, %c3) : (i64, i64, i64, i64) -> i64
    %want = llvm.mlir.addressof @mp_expect : !llvm.ptr
    %same = func.call @t_memeq(%out, %want, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a4 = func.call @t_expect(%a3, %same, %c4) : (i64, i1, i64) -> i64
    return %a4 : i64
  }
}
