// media/codec/ogg: page CRC verification and page header parsing.
// test_ogg_crc: a good page verifies; the same page cut short of its body
// (30 of 32 bytes) and a page with a zeroed checksum do not; the page size
// comes from the page itself, so a caller cannot make the CRC read past
// the bytes it holds (cmd_media used to pass a size computed from lacing
// values that ran past its buffer).  test_ogg_page: the header fields and
// the page size, also for a page whose body runs past len.  Each test
// returns 0 or the number of the first failed check.
module {
  llvm.func @ogg_verify_crc(!llvm.ptr, i64) -> i64
  llvm.func @ogg_parse_page(!llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  func.func private @t_memeq(!llvm.ptr, !llvm.ptr, i64) -> i1

  // 32-byte page, serial 1, one 4-byte segment "test", CRC 0xE78C45A3
  // (polynomial 0x04C11DB7, as libogg's framing.c).
  llvm.mlir.global internal constant @oc_page("OggS\00\02\00\00\00\00\00\00\00\00\01\00\00\00\00\00\00\00\A3E\8C\E7\01\04test")
  // Same header with a zero checksum field.
  llvm.mlir.global internal constant @ogp_page("OggS\00\02\00\00\00\00\00\00\00\00\01\00\00\00\00\00\00\00\00\00\00\00\01\04test")
  llvm.mlir.global internal constant @ogp_expect(dense<[2, 1, 0, 28, 32]> : tensor<5xi64>) : !llvm.array<5 x i64>

  func.func @test_ogg_crc() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c30 = arith.constant 30 : i64
    %c32 = arith.constant 32 : i64
    %c64 = arith.constant 64 : i64
    %cm1 = arith.constant -1 : i64
    %page = llvm.mlir.addressof @oc_page : !llvm.ptr
    %good = llvm.call @ogg_verify_crc(%page, %c32) : (!llvm.ptr, i64) -> i64
    %a1 = func.call @t_expect_eq(%c0, %good, %c0, %c1) : (i64, i64, i64, i64) -> i64
    // Body cut short.
    %cut = llvm.call @ogg_verify_crc(%page, %c30) : (!llvm.ptr, i64) -> i64
    %a2 = func.call @t_expect_eq(%a1, %cut, %cm1, %c2) : (i64, i64, i64, i64) -> i64
    // Wrong checksum.
    %zp = llvm.mlir.addressof @ogp_page : !llvm.ptr
    %bad = llvm.call @ogg_verify_crc(%zp, %c32) : (!llvm.ptr, i64) -> i64
    %a3 = func.call @t_expect_eq(%a2, %bad, %cm1, %c3) : (i64, i64, i64, i64) -> i64
    // More bytes held than the page: only the page is checked.
    %buf = llvm.alloca %c64 x i8 : (i64) -> !llvm.ptr
    "llvm.intr.memcpy"(%buf, %page, %c32) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %tail = llvm.getelementptr %buf[32] : (!llvm.ptr) -> !llvm.ptr, i8
    %x = arith.constant 90 : i8
    "llvm.intr.memset"(%tail, %x, %c32) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
    %more = llvm.call @ogg_verify_crc(%buf, %c64) : (!llvm.ptr, i64) -> i64
    %a4 = func.call @t_expect_eq(%a3, %more, %c0, %c4) : (i64, i64, i64, i64) -> i64
    return %a4 : i64
  }

  func.func @test_ogg_page() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c26 = arith.constant 26 : i64
    %c29 = arith.constant 29 : i64
    %c32 = arith.constant 32 : i64
    %c40 = arith.constant 40 : i64
    %cm1 = arith.constant -1 : i64
    %out = llvm.alloca %c5 x i64 : (i64) -> !llvm.ptr
    %page = llvm.mlir.addressof @ogp_page : !llvm.ptr
    %want = llvm.mlir.addressof @ogp_expect : !llvm.ptr
    %r = llvm.call @ogg_parse_page(%page, %c32, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %same = func.call @t_memeq(%out, %want, %c40) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a1 = func.call @t_expect_eq(%c0, %r, %c5, %c1) : (i64, i64, i64, i64) -> i64
    %a2 = func.call @t_expect(%a1, %same, %c2) : (i64, i1, i64) -> i64
    // The segment table fits, the body does not: parsed, size 32.
    %r2 = llvm.call @ogg_parse_page(%page, %c29, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %same2 = func.call @t_memeq(%out, %want, %c40) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a3 = func.call @t_expect_eq(%a2, %r2, %c5, %c3) : (i64, i64, i64, i64) -> i64
    %a4 = func.call @t_expect(%a3, %same2, %c4) : (i64, i1, i64) -> i64
    // No room for the segment table.
    %r3 = llvm.call @ogg_parse_page(%page, %c26, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %a5 = func.call @t_expect_eq(%a4, %r3, %cm1, %c5) : (i64, i64, i64, i64) -> i64
    return %a5 : i64
  }
}
