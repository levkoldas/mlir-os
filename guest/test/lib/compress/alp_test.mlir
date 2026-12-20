// alp round trip: [100, 200, -300, 123, 400] with factor 100 has one
// exception (123) and decodes to the input.
module {
  llvm.func @alp_decode(!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
  llvm.func @alp_encode(!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @puts(!llvm.ptr)
  llvm.mlir.global internal constant @alp_ok("alp: ok\0A\00")
  llvm.mlir.global internal constant @alp_bad("alp: BAD\0A\00")
  llvm.mlir.global internal constant @alp_vals(dense<[100, 200, -300, 123, 400]> : tensor<5xi64>) {alignment = 64 : i64} : !llvm.array<5 x i64>

  func.func @test_alp() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %fail = arith.constant -1 : i64
    %okm = llvm.mlir.addressof @alp_ok : !llvm.ptr
    %badm = llvm.mlir.addressof @alp_bad : !llvm.ptr
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %c100 = arith.constant 100 : i64
    %one = arith.constant 1 : i32
    %true = arith.constant true
    %vals = llvm.mlir.addressof @alp_vals : !llvm.ptr
    %enc = llvm.alloca %one x !llvm.array<8 x i64> {alignment = 8 : i64} : (i32) -> !llvm.ptr
    %bm = llvm.alloca %one x !llvm.array<8 x i8> {alignment = 8 : i64} : (i32) -> !llvm.ptr
    %dec = llvm.alloca %one x !llvm.array<8 x i64> {alignment = 8 : i64} : (i32) -> !llvm.ptr
    %nexc = llvm.call @alp_encode(%vals, %c5, %c100, %enc, %bm) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
    %rc = llvm.call @alp_decode(%enc, %bm, %c5, %c100, %dec) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %same = scf.for %i = %c0 to %c5 step %c1 iter_args(%good = %true) -> (i1) : i64 {
      %pg = llvm.getelementptr %dec[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %pw = llvm.getelementptr %vals[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %got = llvm.load %pg : !llvm.ptr -> i64
      %exp = llvm.load %pw : !llvm.ptr -> i64
      %eq = arith.cmpi eq, %got, %exp : i64
      %g = arith.andi %good, %eq : i1
      scf.yield %g : i1
    }
    %e1 = arith.cmpi eq, %nexc, %c1 : i64
    %e2 = arith.cmpi eq, %rc, %c0 : i64
    %a = arith.andi %same, %e1 : i1
    %ok = arith.andi %a, %e2 : i1
    %msg = arith.select %ok, %okm, %badm : !llvm.ptr
    llvm.call @puts(%msg) : (!llvm.ptr) -> ()
    %r = arith.select %ok, %c0, %fail : i64
    return %r : i64
  }
}
