// segmax tests on n = 11 (not a power of two): every range maximum
// against a brute-force scan after assigning all values, after a 4-value
// assign that raises and lowers entries, and after a single-value assign;
// out-of-range assigns and queries return -EINVAL.
// Returns 0 or the number of the first failed check.
module {
  llvm.func @segmax_assign(!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @segmax_query(!llvm.ptr, i64, i64, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  llvm.mlir.global internal constant @sgm_input(dense<[5, 2, 7, 1, 9, 3, 8, 4, -6, 0, 6]> : tensor<11xi64>) {alignment = 8 : i64} : !llvm.array<11 x i64>
  llvm.mlir.global internal constant @sgm_patch(dense<[12, -3, 2, 11]> : tensor<4xi64>) {alignment = 8 : i64} : !llvm.array<4 x i64>

  // 0 when every query (l, r) over a[0..n) equals the scan's maximum,
  // else 1.
  func.func private @check_all(%tree: !llvm.ptr, %a: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %min = arith.constant -9223372036854775808 : i64
    %bad = scf.for %l = %c0 to %n step %c1 iter_args(%b = %c0) -> (i64) : i64 {
      %row:2 = scf.for %r = %l to %n step %c1 iter_args(%m = %min, %b1 = %b) -> (i64, i64) : i64 {
        %p = llvm.getelementptr %a[%r] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %v = llvm.load %p : !llvm.ptr -> i64
        %m1 = arith.maxsi %m, %v : i64
        %q = llvm.call @segmax_query(%tree, %n, %l, %r) : (!llvm.ptr, i64, i64, i64) -> i64
        %ne = arith.cmpi ne, %q, %m1 : i64
        %b2 = arith.select %ne, %c1, %b1 : i64
        scf.yield %m1, %b2 : i64, i64
      }
      scf.yield %row#1 : i64
    }
    return %bad : i64
  }

  func.func @test_segmax_basic() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %einval = arith.constant -22 : i64
    %input = llvm.mlir.addressof @sgm_input : !llvm.ptr
    %patch = llvm.mlir.addressof @sgm_patch : !llvm.ptr
    %tree = llvm.alloca %c1 x !llvm.array<22 x i64> : (i64) -> !llvm.ptr
    %a = llvm.alloca %c1 x !llvm.array<11 x i64> : (i64) -> !llvm.ptr
    scf.for %i = %c0 to %c11 step %c1 : i64 {
      %s = llvm.getelementptr %input[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %v = llvm.load %s : !llvm.ptr -> i64
      %d = llvm.getelementptr %a[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %v, %d : i64, !llvm.ptr
    }
    %r1 = llvm.call @segmax_assign(%tree, %c11, %c0, %a, %c11) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %e1 = func.call @t_expect_eq(%c0, %r1, %c0, %c1) : (i64, i64, i64, i64) -> i64
    %b2 = func.call @check_all(%tree, %a, %c11) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %e2 = func.call @t_expect_eq(%e1, %b2, %c0, %c2) : (i64, i64, i64, i64) -> i64
    // a[5..9) = 12, -3, 2, 11: raises a[5], lowers a[6] and a[7].
    scf.for %i = %c0 to %c4 step %c1 : i64 {
      %s = llvm.getelementptr %patch[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %v = llvm.load %s : !llvm.ptr -> i64
      %j = arith.addi %i, %c5 : i64
      %d = llvm.getelementptr %a[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %v, %d : i64, !llvm.ptr
    }
    %r3 = llvm.call @segmax_assign(%tree, %c11, %c5, %patch, %c4) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %e3 = func.call @t_expect_eq(%e2, %r3, %c0, %c3) : (i64, i64, i64, i64) -> i64
    %b4 = func.call @check_all(%tree, %a, %c11) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %e4 = func.call @t_expect_eq(%e3, %b4, %c0, %c4) : (i64, i64, i64, i64) -> i64
    // a[10] = -1 (one leaf, last position).
    %one = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %m1 = arith.constant -1 : i64
    llvm.store %m1, %one : i64, !llvm.ptr
    %d10 = llvm.getelementptr %a[10] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %m1, %d10 : i64, !llvm.ptr
    %r5 = llvm.call @segmax_assign(%tree, %c11, %c10, %one, %c1) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %e5 = func.call @t_expect_eq(%e4, %r5, %c0, %c5) : (i64, i64, i64, i64) -> i64
    %b6 = func.call @check_all(%tree, %a, %c11) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %e6 = func.call @t_expect_eq(%e5, %b6, %c0, %c6) : (i64, i64, i64, i64) -> i64
    %r7 = llvm.call @segmax_assign(%tree, %c11, %c8, %patch, %c4) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %e7 = func.call @t_expect_eq(%e6, %r7, %einval, %c7) : (i64, i64, i64, i64) -> i64
    %r8 = llvm.call @segmax_query(%tree, %c11, %c3, %c11) : (!llvm.ptr, i64, i64, i64) -> i64
    %e8 = func.call @t_expect_eq(%e7, %r8, %einval, %c8) : (i64, i64, i64, i64) -> i64
    %r9 = llvm.call @segmax_query(%tree, %c11, %c4, %c3) : (!llvm.ptr, i64, i64, i64) -> i64
    %e9 = func.call @t_expect_eq(%e8, %r9, %einval, %c9) : (i64, i64, i64, i64) -> i64
    return %e9 : i64
  }
}
