// XXH64 known answers (reference xxHash, seed 0): empty input (null
// pointer), "abc", the check string "123456789", and 31- and 40-byte
// prefixes of a pattern (tail-only and one stripe plus tail).
module {
  llvm.func @puts(!llvm.ptr)
  llvm.func @xxh64(!llvm.ptr, i64, i64) -> i64
  llvm.mlir.global internal constant @x6_ok("xxh64: ok\0A\00")
  llvm.mlir.global internal constant @x6_bad("xxh64: BAD\0A\00")
  llvm.mlir.global internal constant @x6_abc("abc")
  llvm.mlir.global internal constant @x6_vec("123456789")
  llvm.mlir.global internal constant @x6_pat40("abcdefghijklmnopqrstuvwxyzabcdefghijklmn")

  // acc && xxh64(p, len, 0) == want
  func.func private @x6_case(%acc: i1, %p: !llvm.ptr, %len: i64, %want: i64) -> i1 {
    %seed = arith.constant 0 : i64
    %h = llvm.call @xxh64(%p, %len, %seed) : (!llvm.ptr, i64, i64) -> i64
    %eq = arith.cmpi eq, %h, %want : i64
    %r = arith.andi %acc, %eq : i1
    return %r : i1
  }

  func.func @test_xxh64() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c3 = arith.constant 3 : i64
    %c9 = arith.constant 9 : i64
    %c31 = arith.constant 31 : i64
    %c40 = arith.constant 40 : i64
    %fail = arith.constant -1 : i64
    %true = arith.constant true
    %w_empty = arith.constant -1205034819632174695 : i64
    %w_abc = arith.constant 4952883123889572249 : i64
    %w_vec = arith.constant -8306817102742376829 : i64
    %w31 = arith.constant -588808533058512183 : i64
    %w40 = arith.constant 3657638563554174099 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %abc = llvm.mlir.addressof @x6_abc : !llvm.ptr
    %vec = llvm.mlir.addressof @x6_vec : !llvm.ptr
    %pat = llvm.mlir.addressof @x6_pat40 : !llvm.ptr
    %okm = llvm.mlir.addressof @x6_ok : !llvm.ptr
    %badm = llvm.mlir.addressof @x6_bad : !llvm.ptr
    %a1 = func.call @x6_case(%true, %null, %c0, %w_empty) : (i1, !llvm.ptr, i64, i64) -> i1
    %a2 = func.call @x6_case(%a1, %abc, %c3, %w_abc) : (i1, !llvm.ptr, i64, i64) -> i1
    %a3 = func.call @x6_case(%a2, %vec, %c9, %w_vec) : (i1, !llvm.ptr, i64, i64) -> i1
    %a4 = func.call @x6_case(%a3, %pat, %c31, %w31) : (i1, !llvm.ptr, i64, i64) -> i1
    %ok = func.call @x6_case(%a4, %pat, %c40, %w40) : (i1, !llvm.ptr, i64, i64) -> i1
    %msg = arith.select %ok, %okm, %badm : !llvm.ptr
    llvm.call @puts(%msg) : (!llvm.ptr) -> ()
    %r = arith.select %ok, %c0, %fail : i64
    return %r : i64
  }
}
