// media/codec/opus: OpusHead parsing.  Returns 0 or the number of the first
// failed check.
module {
  llvm.func @opus_parse_head(!llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  func.func private @t_memeq(!llvm.ptr, !llvm.ptr, i64) -> i1

  // Version 1, stereo, pre-skip 312, 48 kHz, gain 0, mapping family 0.
  llvm.mlir.global internal constant @op_head("OpusHead\01\028\01\80\BB\00\00\00\00\00")
  llvm.mlir.global internal constant @op_expect(dense<[1, 2, 312, 48000, 0, 0]> : tensor<6xi64>) : !llvm.array<6 x i64>

  func.func @test_opus() -> i64 attributes {test.pure} {
    %one = arith.constant 1 : i32
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c6 = arith.constant 6 : i64
    %c19 = arith.constant 19 : i64
    %c48 = arith.constant 48 : i64
    %out = llvm.alloca %one x !llvm.array<6 x i64> : (i32) -> !llvm.ptr
    %head = llvm.mlir.addressof @op_head : !llvm.ptr
    %want = llvm.mlir.addressof @op_expect : !llvm.ptr
    %r = llvm.call @opus_parse_head(%head, %c19, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %same = func.call @t_memeq(%out, %want, %c48) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a1 = func.call @t_expect_eq(%c0, %r, %c6, %c1) : (i64, i64, i64, i64) -> i64
    %a2 = func.call @t_expect(%a1, %same, %c2) : (i64, i1, i64) -> i64
    return %a2 : i64
  }
}
