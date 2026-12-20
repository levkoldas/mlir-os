// fenwick tests: prefix and range sums over a[i] = i (1-based), after a
// negative point update, with lo = 0 and a negative lo; indices past n are
// clamped (the old bit_prefix walked tree[] from any i, reading past n or
// below 0), bit_add outside [1, n] is refused.
module {
  llvm.func @bit_add(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @bit_prefix(!llvm.ptr, i64, i64) -> i64
  llvm.func @bit_range(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @puts(!llvm.ptr)
  llvm.mlir.global internal constant @fwk_ok("fenwick: ok\0A\00")
  llvm.mlir.global internal constant @fwk_bad("fenwick: BAD\0A\00")

  func.func @test_fenwick_basic() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c13 = arith.constant 13 : i64
    %c18 = arith.constant 18 : i64
    %c36 = arith.constant 36 : i64
    %cm1 = arith.constant -1 : i64
    %cm4 = arith.constant -4 : i64
    %cm5 = arith.constant -5 : i64
    %one = arith.constant 1 : i32
    // tree[0..8] inside 32 words whose 23 words after it hold a
    // sentinel that a read past n would add in.
    %c32 = arith.constant 32 : i64
    %big = arith.constant 1000000 : i64
    %tree = llvm.alloca %one x !llvm.array<32 x i64> : (i32) -> !llvm.ptr
    scf.for %i = %c0 to %c32 step %c1 : i64 {
      %slot = llvm.getelementptr %tree[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %past = arith.cmpi uge, %i, %c9 : i64
      %v = arith.select %past, %big, %c0 : i64
      llvm.store %v, %slot : i64, !llvm.ptr
    }
    // a[i] = i for i = 1..8.
    scf.for %i = %c1 to %c9 step %c1 : i64 {
      %added = llvm.call @bit_add(%tree, %c8, %i, %i) : (!llvm.ptr, i64, i64, i64) -> i64
    }
    %p4 = llvm.call @bit_prefix(%tree, %c8, %c4) : (!llvm.ptr, i64, i64) -> i64
    %r36 = llvm.call @bit_range(%tree, %c8, %c3, %c6) : (!llvm.ptr, i64, i64, i64) -> i64
    %p8 = llvm.call @bit_prefix(%tree, %c8, %c8) : (!llvm.ptr, i64, i64) -> i64
    %upd = llvm.call @bit_add(%tree, %c8, %c4, %cm5) : (!llvm.ptr, i64, i64, i64) -> i64
    %p4b = llvm.call @bit_prefix(%tree, %c8, %c4) : (!llvm.ptr, i64, i64) -> i64
    %r36b = llvm.call @bit_range(%tree, %c8, %c3, %c6) : (!llvm.ptr, i64, i64, i64) -> i64
    %r04 = llvm.call @bit_range(%tree, %c8, %c0, %c4) : (!llvm.ptr, i64, i64, i64) -> i64
    %rneg = llvm.call @bit_range(%tree, %c8, %cm4, %c4) : (!llvm.ptr, i64, i64, i64) -> i64
    // Past n (a[4] = -1 now): prefix(16) = prefix(8) = 31, range(5, 20) =
    // 31 - prefix(4) = 26, range(9, 20) empty, prefix(-3) = 0; add at 9
    // and at 0 refused.
    %c16 = arith.constant 16 : i64
    %c20 = arith.constant 20 : i64
    %c26 = arith.constant 26 : i64
    %c31 = arith.constant 31 : i64
    %cm3 = arith.constant -3 : i64
    %p16 = llvm.call @bit_prefix(%tree, %c8, %c16) : (!llvm.ptr, i64, i64) -> i64
    %r520 = llvm.call @bit_range(%tree, %c8, %c5, %c20) : (!llvm.ptr, i64, i64, i64) -> i64
    %r920 = llvm.call @bit_range(%tree, %c8, %c9, %c20) : (!llvm.ptr, i64, i64, i64) -> i64
    %pm3 = llvm.call @bit_prefix(%tree, %c8, %cm3) : (!llvm.ptr, i64, i64) -> i64
    %add9 = llvm.call @bit_add(%tree, %c8, %c9, %c1) : (!llvm.ptr, i64, i64, i64) -> i64
    %add0 = llvm.call @bit_add(%tree, %c8, %c0, %c1) : (!llvm.ptr, i64, i64, i64) -> i64
    %q0 = arith.cmpi eq, %p16, %c31 : i64
    %q1 = arith.cmpi eq, %r520, %c26 : i64
    %q2 = arith.cmpi eq, %r920, %c0 : i64
    %q3 = arith.cmpi eq, %pm3, %c0 : i64
    %q4 = arith.cmpi eq, %add9, %cm1 : i64
    %q5 = arith.cmpi eq, %add0, %cm1 : i64
    %q01 = arith.andi %q0, %q1 : i1
    %q23 = arith.andi %q2, %q3 : i1
    %q45 = arith.andi %q4, %q5 : i1
    %q03 = arith.andi %q01, %q23 : i1
    %okpast = arith.andi %q03, %q45 : i1
    %ok0 = arith.cmpi eq, %p4, %c10 : i64
    %ok1 = arith.cmpi eq, %r36, %c18 : i64
    %ok2 = arith.cmpi eq, %p8, %c36 : i64
    %ok3 = arith.cmpi eq, %upd, %c0 : i64
    %ok4 = arith.cmpi eq, %p4b, %c5 : i64
    %ok5 = arith.cmpi eq, %r36b, %c13 : i64
    %ok6 = arith.cmpi eq, %r04, %c5 : i64
    %ok7 = arith.cmpi eq, %rneg, %c5 : i64
    %all1 = arith.andi %ok0, %ok1 : i1
    %all2 = arith.andi %all1, %ok2 : i1
    %all3 = arith.andi %all2, %ok3 : i1
    %all4 = arith.andi %all3, %ok4 : i1
    %all5 = arith.andi %all4, %ok5 : i1
    %all6 = arith.andi %all5, %ok6 : i1
    %all7 = arith.andi %all6, %ok7 : i1
    %all8 = arith.andi %all7, %okpast : i1
    %res = scf.if %all8 -> (i64) {
      %msg = llvm.mlir.addressof @fwk_ok : !llvm.ptr
      llvm.call @puts(%msg) : (!llvm.ptr) -> ()
      scf.yield %c0 : i64
    } else {
      %msg = llvm.mlir.addressof @fwk_bad : !llvm.ptr
      llvm.call @puts(%msg) : (!llvm.ptr) -> ()
      scf.yield %cm1 : i64
    }
    return %res : i64
  }
}
