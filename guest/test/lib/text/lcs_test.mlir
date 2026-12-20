// lcs_script: CLRS example (ABCBDAB, BDCABA) has LCS 4, so 9 steps and 4
// keeps, and applying the script to a reproduces b; identical sequences give
// only keeps; disjoint ones delete all of a before inserting all of b.
module {
  llvm.func @lcs_script(!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @puts(!llvm.ptr)
  llvm.mlir.global internal constant @lcs_ok("lcs: ok\0A\00")
  llvm.mlir.global internal constant @lcs_bad("lcs: BAD\0A\00")
  llvm.mlir.global internal constant @lcs_a(dense<[65, 66, 67, 66, 68, 65, 66]> : tensor<7xi64>) : !llvm.array<7 x i64>
  llvm.mlir.global internal constant @lcs_b(dense<[66, 68, 67, 65, 66, 65]> : tensor<6xi64>) : !llvm.array<6 x i64>
  llvm.mlir.global internal constant @lcs_d(dense<[1, 2, 3]> : tensor<3xi64>) : !llvm.array<3 x i64>

  // Keeps in ops[0..n), and whether replaying keeps/inserts yields b.
  func.func private @replay(%ops: !llvm.ptr, %n: i64, %a: !llvm.ptr, %b: !llvm.ptr) -> (i64, i1) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %k0 = arith.constant 0 : i8
    %k1 = arith.constant 1 : i8
    %t = arith.constant true
    %r:4 = scf.for %k = %c0 to %n step %c1 iter_args(%i = %c0, %j = %c0, %keeps = %c0, %ok = %t) -> (i64, i64, i64, i1) : i64 {
      %p = llvm.getelementptr %ops[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %op = llvm.load %p : !llvm.ptr -> i8
      %iskeep = arith.cmpi eq, %op, %k0 : i8
      %isdel = arith.cmpi eq, %op, %k1 : i8
      %fine = scf.if %iskeep -> (i1) {
        %pa = llvm.getelementptr %a[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %pb = llvm.getelementptr %b[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %va = llvm.load %pa : !llvm.ptr -> i64
        %vb = llvm.load %pb : !llvm.ptr -> i64
        %eq = arith.cmpi eq, %va, %vb : i64
        scf.yield %eq : i1
      } else {
        scf.yield %t : i1
      }
      %ok2 = arith.andi %ok, %fine : i1
      %adv_i = arith.ori %iskeep, %isdel : i1
      %notdel = arith.xori %isdel, %t : i1
      %di = arith.extui %adv_i : i1 to i64
      %dj = arith.extui %notdel : i1 to i64
      %dk = arith.extui %iskeep : i1 to i64
      %i2 = arith.addi %i, %di : i64
      %j2 = arith.addi %j, %dj : i64
      %keeps2 = arith.addi %keeps, %dk : i64
      scf.yield %i2, %j2, %keeps2, %ok2 : i64, i64, i64, i1
    }
    return %r#2, %r#3 : i64, i1
  }

  func.func @test_lcs_basic() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %cm1 = arith.constant -1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c16 = arith.constant 16 : i64
    %a = llvm.mlir.addressof @lcs_a : !llvm.ptr
    %b = llvm.mlir.addressof @lcs_b : !llvm.ptr
    %d = llvm.mlir.addressof @lcs_d : !llvm.ptr
    %ops = llvm.alloca %c16 x i8 : (i64) -> !llvm.ptr
    %n1 = llvm.call @lcs_script(%a, %c7, %b, %c6, %ops) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %c9 = arith.constant 9 : i64
    %e1 = arith.cmpi eq, %n1, %c9 : i64
    %r1:2 = func.call @replay(%ops, %n1, %a, %b) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> (i64, i1)
    %e2 = arith.cmpi eq, %r1#0, %c4 : i64
    %n2 = llvm.call @lcs_script(%a, %c7, %a, %c7, %ops) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %r2:2 = func.call @replay(%ops, %n2, %a, %a) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> (i64, i1)
    %e3 = arith.cmpi eq, %n2, %c7 : i64
    %e4 = arith.cmpi eq, %r2#0, %c7 : i64
    %n3 = llvm.call @lcs_script(%d, %c3, %b, %c3, %ops) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %e5 = arith.cmpi eq, %n3, %c6 : i64
    %p0 = llvm.getelementptr %ops[2] : (!llvm.ptr) -> !llvm.ptr, i8
    %p1 = llvm.getelementptr %ops[3] : (!llvm.ptr) -> !llvm.ptr, i8
    %o0 = llvm.load %p0 : !llvm.ptr -> i8
    %o1 = llvm.load %p1 : !llvm.ptr -> i8
    %del = arith.constant 1 : i8
    %ins = arith.constant 2 : i8
    %e6 = arith.cmpi eq, %o0, %del : i8
    %e7 = arith.cmpi eq, %o1, %ins : i8
    %a1 = arith.andi %e1, %e2 : i1
    %a2 = arith.andi %a1, %r1#1 : i1
    %a3 = arith.andi %a2, %e3 : i1
    %a4 = arith.andi %a3, %e4 : i1
    %a5 = arith.andi %a4, %r2#1 : i1
    %a6 = arith.andi %a5, %e5 : i1
    %a7 = arith.andi %a6, %e6 : i1
    %pass = arith.andi %a7, %e7 : i1
    %res = scf.if %pass -> (i64) {
      %okp = llvm.mlir.addressof @lcs_ok : !llvm.ptr
      llvm.call @puts(%okp) : (!llvm.ptr) -> ()
      scf.yield %c0 : i64
    } else {
      %badp = llvm.mlir.addressof @lcs_bad : !llvm.ptr
      llvm.call @puts(%badp) : (!llvm.ptr) -> ()
      scf.yield %cm1 : i64
    }
    return %res : i64
  }
}
