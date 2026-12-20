// bitset tests.
//
// test_bitset_bset: set/count/test/clear on 256-bit sets, out-of-range
//   indices rejected (-1), and the top bit 255.
// test_bitset_concurrent: one batch task per CPU sets and clears its own
//   bit of the same word 20000 times, then sets it; every bit survives (a
//   non-atomic read-modify-write would lose other tasks' bits).
module {
  llvm.mlir.global external @cpu_count() : i64
  llvm.func @bset_clear(!llvm.ptr, i64) -> i64
  llvm.func @bset_count(!llvm.ptr) -> i64
  llvm.func @bset_set(!llvm.ptr, i64) -> i64
  llvm.func @bset_test(!llvm.ptr, i64) -> i64
  llvm.func @t_expect_eq(i64, i64, i64, i64) -> i64
  llvm.mlir.global internal @bset_a(dense<0> : tensor<4xi64>) {alignment = 32 : i64} : !llvm.array<4 x i64>
  llvm.mlir.global internal @bset_hi(dense<0> : tensor<4xi64>) {alignment = 32 : i64} : !llvm.array<4 x i64>
  llvm.mlir.global internal @bset_shared(dense<0> : tensor<4xi64>) {alignment = 32 : i64} : !llvm.array<4 x i64>

  func.func @test_bitset_bset() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c65 = arith.constant 65 : i64
    %c200 = arith.constant 200 : i64
    %c255 = arith.constant 255 : i64
    %c256 = arith.constant 256 : i64
    %cm1 = arith.constant -1 : i64
    %a = llvm.mlir.addressof @bset_a : !llvm.ptr
    %hi = llvm.mlir.addressof @bset_hi : !llvm.ptr
    %s0 = llvm.call @bset_set(%a, %c1) : (!llvm.ptr, i64) -> i64
    %s1 = llvm.call @bset_set(%a, %c65) : (!llvm.ptr, i64) -> i64
    %s2 = llvm.call @bset_set(%a, %c200) : (!llvm.ptr, i64) -> i64
    %s01 = arith.ori %s0, %s1 : i64
    %s012 = arith.ori %s01, %s2 : i64
    %e1 = llvm.call @t_expect_eq(%c0, %s012, %c0, %c1) : (i64, i64, i64, i64) -> i64
    %oob = llvm.call @bset_set(%a, %c256) : (!llvm.ptr, i64) -> i64
    %e2 = llvm.call @t_expect_eq(%e1, %oob, %cm1, %c2) : (i64, i64, i64, i64) -> i64
    %na = llvm.call @bset_count(%a) : (!llvm.ptr) -> i64
    %e3 = llvm.call @t_expect_eq(%e2, %na, %c3, %c3) : (i64, i64, i64, i64) -> i64
    %t65 = llvm.call @bset_test(%a, %c65) : (!llvm.ptr, i64) -> i64
    %e4 = llvm.call @t_expect_eq(%e3, %t65, %c1, %c4) : (i64, i64, i64, i64) -> i64
    %clr = llvm.call @bset_clear(%a, %c65) : (!llvm.ptr, i64) -> i64
    %cleared = llvm.call @bset_test(%a, %c65) : (!llvm.ptr, i64) -> i64
    %e5 = llvm.call @t_expect_eq(%e4, %cleared, %c0, %c5) : (i64, i64, i64, i64) -> i64
    %t1 = llvm.call @bset_test(%a, %c1) : (!llvm.ptr, i64) -> i64
    %e6 = llvm.call @t_expect_eq(%e5, %t1, %c1, %c6) : (i64, i64, i64, i64) -> i64
    %shi = llvm.call @bset_set(%hi, %c255) : (!llvm.ptr, i64) -> i64
    %thi = llvm.call @bset_test(%hi, %c255) : (!llvm.ptr, i64) -> i64
    %e7 = llvm.call @t_expect_eq(%e6, %thi, %c1, %c7) : (i64, i64, i64, i64) -> i64
    %toob = llvm.call @bset_test(%hi, %c256) : (!llvm.ptr, i64) -> i64
    %coob = llvm.call @bset_clear(%hi, %c256) : (!llvm.ptr, i64) -> i64
    %both = arith.andi %toob, %coob : i64
    %e8 = llvm.call @t_expect_eq(%e7, %both, %cm1, %c8) : (i64, i64, i64, i64) -> i64
    return %e8 : i64
  }

  func.func private @bset_worker(%arg: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %rounds = arith.constant 20000 : i64
    %bit = llvm.ptrtoint %arg : !llvm.ptr to i64
    %s = llvm.mlir.addressof @bset_shared : !llvm.ptr
    scf.for %i = %c0 to %rounds step %c1 : i64 {
      %a = llvm.call @bset_set(%s, %bit) : (!llvm.ptr, i64) -> i64
      %b = llvm.call @bset_clear(%s, %bit) : (!llvm.ptr, i64) -> i64
    }
    %f = llvm.call @bset_set(%s, %bit) : (!llvm.ptr, i64) -> i64
    return %c0 : i64
  }

  func.func @test_bitset_concurrent() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c64 = arith.constant 64 : i64
    %s = llvm.mlir.addressof @bset_shared : !llvm.ptr
    scf.for %w = %c0 to %c4 step %c1 : i64 {
      %p = llvm.getelementptr %s[%w] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %c0, %p : i64, !llvm.ptr
    }
    %cpg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %n0 = llvm.load %cpg : !llvm.ptr -> i64
    %n = arith.minui %n0, %c64 : i64
    %tasks = llvm.alloca %c64 x !llvm.ptr : (i64) -> !llvm.ptr
    scf.for %i = %c0 to %n step %c1 : i64 {
      %arg = llvm.inttoptr %i : i64 to !llvm.ptr
      %t = work.spawn @bset_worker(%arg) batch
      %slot = llvm.getelementptr %tasks[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      llvm.store %t, %slot : !llvm.ptr, !llvm.ptr
    }
    scf.for %i = %c0 to %n step %c1 : i64 {
      %slot = llvm.getelementptr %tasks[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %t = llvm.load %slot : !llvm.ptr -> !llvm.ptr
      %e = work.join %t
    }
    %cnt = llvm.call @bset_count(%s) : (!llvm.ptr) -> i64
    %e1 = llvm.call @t_expect_eq(%c0, %cnt, %n, %c1) : (i64, i64, i64, i64) -> i64
    return %e1 : i64
  }
}
