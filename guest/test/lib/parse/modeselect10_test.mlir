// mode_select10_cdb builds a MODE SELECT(10) CDB and rejects a bad flag.
module {
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @mode_select10_cdb(!llvm.ptr, i64, i64, i64, i64) -> i64
  llvm.func @puts(!llvm.ptr)
  llvm.mlir.global internal constant @msl_ok("msel10: ok\0A\00")
  llvm.mlir.global internal constant @msl_bad("msel10: BAD\0A\00")
  llvm.mlir.global internal constant @msl_expect("U\10\00\00\00\00\00\00D\00") {alignment = 1 : i64}

  func.func @test_modeselect10_basic() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c10 = arith.constant 10 : i64
    %c68 = arith.constant 68 : i64
    %cm1 = arith.constant -1 : i64
    %z32 = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    %cdb = llvm.alloca %one x !llvm.array<10 x i8> {alignment = 1 : i64} : (i32) -> !llvm.ptr
    %r1 = llvm.call @mode_select10_cdb(%cdb, %c68, %c1, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %r2 = llvm.call @mode_select10_cdb(%cdb, %c68, %c2, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %expect = llvm.mlir.addressof @msl_expect : !llvm.ptr
    %d = llvm.call @memcmp(%cdb, %expect, %c10) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %k1 = arith.cmpi eq, %r1, %c0 : i64
    %k2 = arith.cmpi eq, %r2, %cm1 : i64
    %k3 = arith.cmpi eq, %d, %z32 : i32
    %a1 = arith.andi %k1, %k2 : i1
    %pass = arith.andi %a1, %k3 : i1
    %res = scf.if %pass -> (i64) {
      %okp = llvm.mlir.addressof @msl_ok : !llvm.ptr
      llvm.call @puts(%okp) : (!llvm.ptr) -> ()
      scf.yield %c0 : i64
    } else {
      %badp = llvm.mlir.addressof @msl_bad : !llvm.ptr
      llvm.call @puts(%badp) : (!llvm.ptr) -> ()
      scf.yield %cm1 : i64
    }
    return %res : i64
  }
}
