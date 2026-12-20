// fletcher16 known-answer tests: "Wikipedia" -> 0xEE9A (-4454 as i16) and
// the check string "123456789" -> 0x1EDE.
module {
  llvm.func @fletcher16(!llvm.ptr, i64) -> i16
  llvm.func @puts(!llvm.ptr)
  llvm.mlir.global internal constant @f16_ok("flet16: ok\0A\00")
  llvm.mlir.global internal constant @f16_bad("flet16: BAD\0A\00")
  llvm.mlir.global internal constant @f16_wiki("Wikipedia")
  llvm.mlir.global internal constant @f16_digits("123456789")

  func.func @test_fletcher16() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %fail = arith.constant -1 : i64
    %c9 = arith.constant 9 : i64
    %want_wiki = arith.constant -4454 : i16
    %want_digits = arith.constant 7902 : i16
    %wiki = llvm.mlir.addressof @f16_wiki : !llvm.ptr
    %digits = llvm.mlir.addressof @f16_digits : !llvm.ptr
    %okm = llvm.mlir.addressof @f16_ok : !llvm.ptr
    %badm = llvm.mlir.addressof @f16_bad : !llvm.ptr
    %h1 = llvm.call @fletcher16(%wiki, %c9) : (!llvm.ptr, i64) -> i16
    %h2 = llvm.call @fletcher16(%digits, %c9) : (!llvm.ptr, i64) -> i16
    %e1 = arith.cmpi eq, %h1, %want_wiki : i16
    %e2 = arith.cmpi eq, %h2, %want_digits : i16
    %ok = arith.andi %e1, %e2 : i1
    %msg = arith.select %ok, %okm, %badm : !llvm.ptr
    llvm.call @puts(%msg) : (!llvm.ptr) -> ()
    %r = arith.select %ok, %c0, %fail : i64
    return %r : i64
  }
}
