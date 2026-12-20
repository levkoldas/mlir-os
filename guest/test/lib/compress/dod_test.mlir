// delta-of-delta round trip of 6 timestamps: the stream is longer than the
// 64-bit header and decodes to the input.
module {
  llvm.func @dod_decode(!llvm.ptr, i64, i64, !llvm.ptr) -> i64
  llvm.func @dod_encode(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @puts(!llvm.ptr)
  llvm.mlir.global internal constant @dod_ok("dod: ok\0A\00")
  llvm.mlir.global internal constant @dod_bad("dod: BAD\0A\00")
  llvm.mlir.global internal constant @dod_ts(dense<[1000, 1010, 1020, 1030, 1035, 1050]> : tensor<6xi64>) {alignment = 64 : i64} : !llvm.array<6 x i64>

  func.func @test_dod() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %fail = arith.constant -1 : i64
    %okm = llvm.mlir.addressof @dod_ok : !llvm.ptr
    %badm = llvm.mlir.addressof @dod_bad : !llvm.ptr
    %c1 = arith.constant 1 : i64
    %c6 = arith.constant 6 : i64
    %c64 = arith.constant 64 : i64
    %one = arith.constant 1 : i32
    %true = arith.constant true
    %ts = llvm.mlir.addressof @dod_ts : !llvm.ptr
    %buf = llvm.alloca %one x !llvm.array<128 x i8> {alignment = 8 : i64} : (i32) -> !llvm.ptr
    %dec = llvm.alloca %one x !llvm.array<6 x i64> {alignment = 8 : i64} : (i32) -> !llvm.ptr
    %nbits = llvm.call @dod_encode(%ts, %c6, %buf) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %rc = llvm.call @dod_decode(%buf, %nbits, %c6, %dec) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %same = scf.for %i = %c0 to %c6 step %c1 iter_args(%good = %true) -> (i1) : i64 {
      %pg = llvm.getelementptr %dec[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %pw = llvm.getelementptr %ts[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %got = llvm.load %pg : !llvm.ptr -> i64
      %exp = llvm.load %pw : !llvm.ptr -> i64
      %eq = arith.cmpi eq, %got, %exp : i64
      %g = arith.andi %good, %eq : i1
      scf.yield %g : i1
    }
    %e1 = arith.cmpi eq, %rc, %c0 : i64
    %e2 = arith.cmpi sgt, %nbits, %c64 : i64
    %a = arith.andi %same, %e1 : i1
    %ok = arith.andi %a, %e2 : i1
    %msg = arith.select %ok, %okm, %badm : !llvm.ptr
    llvm.call @puts(%msg) : (!llvm.ptr) -> ()
    %r = arith.select %ok, %c0, %fail : i64
    return %r : i64
  }
}
