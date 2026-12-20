// XXH32 known answers (reference xxHash): the check string, the empty
// input, a 20-byte input (one stripe plus tail), prefixes of length 4..7,
// 15 and 23 of a pattern with seed 0x01020304 or 0, and an exact 32-byte
// two-stripe input.
module {
  llvm.func @puts(!llvm.ptr)
  llvm.func @xxh32(!llvm.ptr, i64, i32) -> i32
  llvm.mlir.global internal constant @x3_ok("xxh32: ok\0A\00")
  llvm.mlir.global internal constant @x3_bad("xxh32: BAD\0A\00")
  llvm.mlir.global internal constant @x3_v("123456789\00")
  llvm.mlir.global internal constant @x3_empty(dense<0> : tensor<1xi8>) : !llvm.array<1 x i8>
  llvm.mlir.global internal constant @x3_long("01234567890123456789\00")
  llvm.mlir.global internal constant @x3_pat("abcdefghijklmnopqrstuvw")
  llvm.mlir.global internal constant @x3_pat32("abcdefghijklmnopqrstuvwxyzabcdef")

  // acc && xxh32(p, len, seed) == want
  func.func private @x3_case(%acc: i1, %p: !llvm.ptr, %len: i64, %seed: i32, %want: i32) -> i1 {
    %h = llvm.call @xxh32(%p, %len, %seed) : (!llvm.ptr, i64, i32) -> i32
    %eq = arith.cmpi eq, %h, %want : i32
    %r = arith.andi %acc, %eq : i1
    return %r : i1
  }

  func.func @test_xxh32() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c9 = arith.constant 9 : i64
    %c15 = arith.constant 15 : i64
    %c20 = arith.constant 20 : i64
    %c23 = arith.constant 23 : i64
    %c32 = arith.constant 32 : i64
    %fail = arith.constant -1 : i64
    %true = arith.constant true
    %s0 = arith.constant 0 : i32
    %s1 = arith.constant 16909060 : i32
    %w_v = arith.constant -1820611225 : i32
    %w_empty = arith.constant 46947589 : i32
    %w_long = arith.constant 1904468236 : i32
    %w4 = arith.constant -773013579 : i32
    %w5 = arith.constant 1930503856 : i32
    %w6 = arith.constant -1908145236 : i32
    %w7 = arith.constant -1968846361 : i32
    %w23 = arith.constant -804674856 : i32
    %w15 = arith.constant -1189567627 : i32
    %w32 = arith.constant -1622661248 : i32
    %v = llvm.mlir.addressof @x3_v : !llvm.ptr
    %empty = llvm.mlir.addressof @x3_empty : !llvm.ptr
    %long = llvm.mlir.addressof @x3_long : !llvm.ptr
    %pat = llvm.mlir.addressof @x3_pat : !llvm.ptr
    %pat32 = llvm.mlir.addressof @x3_pat32 : !llvm.ptr
    %okm = llvm.mlir.addressof @x3_ok : !llvm.ptr
    %badm = llvm.mlir.addressof @x3_bad : !llvm.ptr
    %a1 = func.call @x3_case(%true, %v, %c9, %s0, %w_v) : (i1, !llvm.ptr, i64, i32, i32) -> i1
    %a2 = func.call @x3_case(%a1, %empty, %c0, %s0, %w_empty) : (i1, !llvm.ptr, i64, i32, i32) -> i1
    %a3 = func.call @x3_case(%a2, %long, %c20, %s0, %w_long) : (i1, !llvm.ptr, i64, i32, i32) -> i1
    %a4 = func.call @x3_case(%a3, %pat, %c4, %s1, %w4) : (i1, !llvm.ptr, i64, i32, i32) -> i1
    %a5 = func.call @x3_case(%a4, %pat, %c5, %s1, %w5) : (i1, !llvm.ptr, i64, i32, i32) -> i1
    %a6 = func.call @x3_case(%a5, %pat, %c6, %s1, %w6) : (i1, !llvm.ptr, i64, i32, i32) -> i1
    %a7 = func.call @x3_case(%a6, %pat, %c7, %s1, %w7) : (i1, !llvm.ptr, i64, i32, i32) -> i1
    %a8 = func.call @x3_case(%a7, %pat, %c23, %s1, %w23) : (i1, !llvm.ptr, i64, i32, i32) -> i1
    %a9 = func.call @x3_case(%a8, %pat, %c15, %s0, %w15) : (i1, !llvm.ptr, i64, i32, i32) -> i1
    %ok = func.call @x3_case(%a9, %pat32, %c32, %s0, %w32) : (i1, !llvm.ptr, i64, i32, i32) -> i1
    %msg = arith.select %ok, %okm, %badm : !llvm.ptr
    llvm.call @puts(%msg) : (!llvm.ptr) -> ()
    %r = arith.select %ok, %c0, %fail : i64
    return %r : i64
  }
}
