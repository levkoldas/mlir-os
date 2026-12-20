// media/codec/midi: MThd header of a format 0, one-track, 480 ticks per
// quarter file.  Returns 0 or the number of the first failed check.
module {
  llvm.func @midi_parse_header(!llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  func.func private @t_memeq(!llvm.ptr, !llvm.ptr, i64) -> i1

  llvm.mlir.global internal constant @mid_file("MThd\00\00\00\06\00\00\00\01\01\E0")
  llvm.mlir.global internal constant @mid_expect(dense<[0, 1, 480]> : tensor<3xi64>) : !llvm.array<3 x i64>

  func.func @test_midi() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c14 = arith.constant 14 : i64
    %c24 = arith.constant 24 : i64
    %one = arith.constant 1 : i32
    %file = llvm.mlir.addressof @mid_file : !llvm.ptr
    %want = llvm.mlir.addressof @mid_expect : !llvm.ptr
    %out = llvm.alloca %one x !llvm.array<3 x i64> : (i32) -> !llvm.ptr
    %n = llvm.call @midi_parse_header(%file, %c14, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %r1 = func.call @t_expect_eq(%c0, %n, %c3, %c1) : (i64, i64, i64, i64) -> i64
    %ok = func.call @t_memeq(%out, %want, %c24) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %r2 = func.call @t_expect(%r1, %ok, %c2) : (i64, i1, i64) -> i64
    return %r2 : i64
  }
}
