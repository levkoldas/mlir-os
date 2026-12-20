// Eytzinger search (lib/sort/eytzinger.mlir).
//   test_eytzinger_small  hand-laid trees: 1..7 at [_, 4, 2, 6, 1, 3, 5, 7]
//       (complete) and 1..6 at [_, 4, 2, 6, 1, 3, 5] (last level partial)
//       every key is found at its node, keys 0 and 8 / 7 and the empty
//       table give -1; a table holding 2^63 and 2^64 - 1 is searched in
//       unsigned order.  Codes 1..5.
//   test_eytzinger_blocklist  the generated resolver blocklist keys
//       (@dns_block_key, the production table): every node k is found at
//       k, and of 65536 random keys exactly those a linear scan finds are
//       found.  Codes 11, 12.
module {
  func.func private @t_expect(i64, i1, i64) -> i64
  llvm.func @ez_search(!llvm.ptr, i64, i64) -> i64
  llvm.mlir.global external constant @dns_block_count() : i64
  llvm.mlir.global external constant @dns_block_key() : !llvm.array<0 x i64>
  llvm.mlir.global internal constant @t7(dense<[0, 4, 2, 6, 1, 3, 5, 7]> : tensor<8xi64>) : !llvm.array<8 x i64>
  llvm.mlir.global internal constant @t6(dense<[0, 4, 2, 6, 1, 3, 5]> : tensor<7xi64>) : !llvm.array<7 x i64>
  // Sorted 5, 2^63, 2^64 - 1 (unsigned): root 2^63.
  llvm.mlir.global internal constant @tu(dense<[0, -9223372036854775808, 5, -1]> : tensor<4xi64>) : !llvm.array<4 x i64>

  func.func private @ld(%a: !llvm.ptr, %i: i64) -> i64 {
    %p = llvm.getelementptr %a[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %p : !llvm.ptr -> i64
    return %v : i64
  }

  // Every node k of t[1..n] is found at k: 0, else code.
  func.func private @all_found(%t: !llvm.ptr, %n: i64, %acc: i64, %code: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %n1 = arith.addi %n, %c1 : i64
    %r = scf.for %k = %c1 to %n1 step %c1 iter_args(%a = %acc) -> (i64) : i64 {
      %v = func.call @ld(%t, %k) : (!llvm.ptr, i64) -> i64
      %g = llvm.call @ez_search(%t, %n, %v) : (!llvm.ptr, i64, i64) -> i64
      %ok = arith.cmpi eq, %g, %k : i64
      %a1 = func.call @t_expect(%a, %ok, %code) : (i64, i1, i64) -> i64
      scf.yield %a1 : i64
    }
    return %r : i64
  }

  func.func private @absent(%t: !llvm.ptr, %n: i64, %key: i64, %acc: i64, %code: i64) -> i64 {
    %cm1 = arith.constant -1 : i64
    %g = llvm.call @ez_search(%t, %n, %key) : (!llvm.ptr, i64, i64) -> i64
    %ok = arith.cmpi eq, %g, %cm1 : i64
    %a = func.call @t_expect(%acc, %ok, %code) : (i64, i1, i64) -> i64
    return %a : i64
  }

  func.func @test_eytzinger_small() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %t7 = llvm.mlir.addressof @t7 : !llvm.ptr
    %t6 = llvm.mlir.addressof @t6 : !llvm.ptr
    %tu = llvm.mlir.addressof @tu : !llvm.ptr
    %a1 = func.call @all_found(%t7, %c7, %c0, %c1) : (!llvm.ptr, i64, i64, i64) -> i64
    %a2 = func.call @absent(%t7, %c7, %c0, %a1, %c2) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %a3 = func.call @absent(%t7, %c7, %c8, %a2, %c2) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %a4 = func.call @all_found(%t6, %c6, %a3, %c3) : (!llvm.ptr, i64, i64, i64) -> i64
    %a5 = func.call @absent(%t6, %c6, %c7, %a4, %c4) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %a6 = func.call @absent(%t6, %c0, %c4, %a5, %c4) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %a7 = func.call @all_found(%tu, %c3, %a6, %c5) : (!llvm.ptr, i64, i64, i64) -> i64
    %a8 = func.call @absent(%tu, %c3, %c6, %a7, %c5) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    return %a8 : i64
  }

  func.func @test_eytzinger_blocklist() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c11 = arith.constant 11 : i64
    %c12 = arith.constant 12 : i64
    %cm1 = arith.constant -1 : i64
    %rounds = arith.constant 65536 : i64
    %mul = arith.constant 6364136223846793005 : i64
    %inc = arith.constant 1442695040888963407 : i64
    %cg = llvm.mlir.addressof @dns_block_count : !llvm.ptr
    %n = llvm.load %cg : !llvm.ptr -> i64
    %t = llvm.mlir.addressof @dns_block_key : !llvm.ptr
    %a1 = func.call @all_found(%t, %n, %c0, %c11) : (!llvm.ptr, i64, i64, i64) -> i64
    %n1 = arith.addi %n, %c1 : i64
    %r:2 = scf.for %i = %c0 to %rounds step %c1 iter_args(%acc = %a1, %x = %c1) -> (i64, i64) : i64 {
      %x1 = arith.muli %x, %mul : i64
      %x2 = arith.addi %x1, %inc : i64
      %g = llvm.call @ez_search(%t, %n, %x2) : (!llvm.ptr, i64, i64) -> i64
      %want = scf.for %k = %c1 to %n1 step %c1 iter_args(%w = %cm1) -> (i64) : i64 {
        %v = func.call @ld(%t, %k) : (!llvm.ptr, i64) -> i64
        %eq = arith.cmpi eq, %v, %x2 : i64
        %w1 = arith.select %eq, %k, %w : i64
        scf.yield %w1 : i64
      }
      %ok = arith.cmpi eq, %g, %want : i64
      %acc1 = func.call @t_expect(%acc, %ok, %c12) : (i64, i1, i64) -> i64
      scf.yield %acc1, %x2 : i64, i64
    }
    return %r#0 : i64
  }
}
