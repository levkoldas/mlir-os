// media/codec/id3v2: header of an ID3v2.3 tag with no flags and 16 bytes of
// frames, and refusal of a header whose size byte has bit 7 set (not
// synchsafe) or whose version is 0xFF.  Returns 0 or the number of the
// first failed check.
module {
  llvm.func @id3v2_parse(!llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  func.func private @t_memeq(!llvm.ptr, !llvm.ptr, i64) -> i1

  llvm.mlir.global internal constant @id3_tag("ID3\03\00\00\00\00\00\10")
  llvm.mlir.global internal constant @id3_unsafe("ID3\03\00\00\00\00\80\10")
  llvm.mlir.global internal constant @id3_ver("ID3\FF\00\00\00\00\00\10")
  llvm.mlir.global internal constant @id3_expect(dense<[3, 0, 16]> : tensor<3xi64>) : !llvm.array<3 x i64>

  func.func @test_id3v2() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c10 = arith.constant 10 : i64
    %c24 = arith.constant 24 : i64
    %one = arith.constant 1 : i32
    %tag = llvm.mlir.addressof @id3_tag : !llvm.ptr
    %want = llvm.mlir.addressof @id3_expect : !llvm.ptr
    %out = llvm.alloca %one x !llvm.array<3 x i64> : (i32) -> !llvm.ptr
    %n = llvm.call @id3v2_parse(%tag, %c10, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %r1 = func.call @t_expect_eq(%c0, %n, %c3, %c1) : (i64, i64, i64, i64) -> i64
    %ok = func.call @t_memeq(%out, %want, %c24) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %r2 = func.call @t_expect(%r1, %ok, %c2) : (i64, i1, i64) -> i64
    %m1 = arith.constant -1 : i64
    %c4 = arith.constant 4 : i64
    %un = llvm.mlir.addressof @id3_unsafe : !llvm.ptr
    %n2 = llvm.call @id3v2_parse(%un, %c10, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %r3 = func.call @t_expect_eq(%r2, %n2, %m1, %c3) : (i64, i64, i64, i64) -> i64
    %vf = llvm.mlir.addressof @id3_ver : !llvm.ptr
    %n3 = llvm.call @id3v2_parse(%vf, %c10, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %r4 = func.call @t_expect_eq(%r3, %n3, %m1, %c4) : (i64, i64, i64, i64) -> i64
    return %r4 : i64
  }
}
