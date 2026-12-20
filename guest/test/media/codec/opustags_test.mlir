// media/codec/opustags: OpusTags parsing, including truncated headers.
// Returns 0 or the number of the first failed check.
module {
  llvm.func @opus_parse_tags(!llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  func.func private @t_memeq(!llvm.ptr, !llvm.ptr, i64) -> i1

  // Vendor "abc", one comment "hello".
  llvm.mlir.global internal constant @ot_head("OpusTags\03\00\00\00abc\01\00\00\00\05\00\00\00hello")
  llvm.mlir.global internal constant @ot_expect(dense<[3, 1, 5, 28]> : tensor<4xi64>) : !llvm.array<4 x i64>

  func.func @test_opustags() -> i64 attributes {test.pure} {
    %one = arith.constant 1 : i32
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c18 = arith.constant 18 : i64
    %c22 = arith.constant 22 : i64
    %c28 = arith.constant 28 : i64
    %c32 = arith.constant 32 : i64
    %cm1 = arith.constant -1 : i64
    %out = llvm.alloca %one x !llvm.array<4 x i64> : (i32) -> !llvm.ptr
    %head = llvm.mlir.addressof @ot_head : !llvm.ptr
    %want = llvm.mlir.addressof @ot_expect : !llvm.ptr
    %r = llvm.call @opus_parse_tags(%head, %c28, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %same = func.call @t_memeq(%out, %want, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    // Cut inside the comment count, then inside the first comment.
    %r18 = llvm.call @opus_parse_tags(%head, %c18, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %r22 = llvm.call @opus_parse_tags(%head, %c22, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %a1 = func.call @t_expect_eq(%c0, %r, %c4, %c1) : (i64, i64, i64, i64) -> i64
    %a2 = func.call @t_expect(%a1, %same, %c2) : (i64, i1, i64) -> i64
    %a3 = func.call @t_expect_eq(%a2, %r18, %cm1, %c3) : (i64, i64, i64, i64) -> i64
    %a4 = func.call @t_expect_eq(%a3, %r22, %cm1, %c4) : (i64, i64, i64, i64) -> i64
    return %a4 : i64
  }
}
