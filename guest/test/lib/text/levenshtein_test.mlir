// levenshtein: kitten/sitting = 3, identical = 0, empty vs "abc" = 3;
// test_levenshtein_random: 3000 random pairs over a 4-letter alphabet,
// lengths 0..64 against 0..100 (both argument orders), equal to the
// two-row Wagner-Fischer dynamic program; both longer than 64: -1.
module {
  llvm.func @levenshtein(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @puts(!llvm.ptr)
  llvm.mlir.global internal constant @lev_ok("lev: ok\0A\00")
  llvm.mlir.global internal constant @lev_bad("lev: BAD\0A\00")
  llvm.mlir.global internal constant @lev_kitten("kitten") {alignment = 1 : i64}
  llvm.mlir.global internal constant @lev_sitting("sitting") {alignment = 1 : i64}
  llvm.mlir.global internal constant @lev_abc("abc") {alignment = 1 : i64}

  func.func @test_levenshtein_basic() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %cm1 = arith.constant -1 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c3 = arith.constant 3 : i64
    %g_lev_kitten = llvm.mlir.addressof @lev_kitten : !llvm.ptr
    %g_lev_sitting = llvm.mlir.addressof @lev_sitting : !llvm.ptr
    %g_lev_abc = llvm.mlir.addressof @lev_abc : !llvm.ptr
    %v1 = llvm.call @levenshtein(%g_lev_kitten, %c6, %g_lev_sitting, %c7) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %e2 = arith.cmpi eq, %v1, %c3 : i64
    %v3 = llvm.call @levenshtein(%g_lev_abc, %c3, %g_lev_abc, %c3) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %e4 = arith.cmpi eq, %v3, %c0 : i64
    %v5 = llvm.call @levenshtein(%g_lev_abc, %c0, %g_lev_abc, %c3) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %e6 = arith.cmpi eq, %v5, %c3 : i64
    %all0 = arith.andi %e2, %e4 : i1
    %pass = arith.andi %all0, %e6 : i1
    %res = scf.if %pass -> (i64) {
      %okp = llvm.mlir.addressof @lev_ok : !llvm.ptr
      llvm.call @puts(%okp) : (!llvm.ptr) -> ()
      scf.yield %c0 : i64
    } else {
      %badp = llvm.mlir.addressof @lev_bad : !llvm.ptr
      llvm.call @puts(%badp) : (!llvm.ptr) -> ()
      scf.yield %cm1 : i64
    }
    return %res : i64
  }

  func.func private @lv_xs(%x: i64) -> i64 {
    %c7 = arith.constant 7 : i64
    %c13 = arith.constant 13 : i64
    %c17 = arith.constant 17 : i64
    %a = arith.shli %x, %c13 : i64
    %x1 = arith.xori %x, %a : i64
    %b = arith.shrui %x1, %c7 : i64
    %x2 = arith.xori %x1, %b : i64
    %c = arith.shli %x2, %c17 : i64
    %x3 = arith.xori %x2, %c : i64
    return %x3 : i64
  }

  // n random bytes 'a'..'d' into p; returns the next state.
  func.func private @lv_fill(%p: !llvm.ptr, %n: i64, %x0: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c97 = arith.constant 97 : i64
    %x = scf.for %i = %c0 to %n step %c1 iter_args(%s = %x0) -> (i64) : i64 {
      %s1 = func.call @lv_xs(%s) : (i64) -> i64
      %v0 = arith.andi %s1, %c3 : i64
      %v = arith.addi %v0, %c97 : i64
      %t = arith.trunci %v : i64 to i8
      %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %t, %q : i8, !llvm.ptr
      scf.yield %s1 : i64
    }
    return %x : i64
  }

  // Wagner-Fischer with two rows of nb + 1 <= 128 words.
  func.func private @lv_ref(%a: !llvm.ptr, %na: i64, %b: !llvm.ptr, %nb: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c128 = arith.constant 128 : i64
    %prev = llvm.alloca %c128 x i64 : (i64) -> !llvm.ptr
    %cur = llvm.alloca %c128 x i64 : (i64) -> !llvm.ptr
    %nb1 = arith.addi %nb, %c1 : i64
    %na1 = arith.addi %na, %c1 : i64
    scf.for %j = %c0 to %nb1 step %c1 : i64 {
      %pj = llvm.getelementptr %prev[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %j, %pj : i64, !llvm.ptr
    }
    scf.for %i = %c1 to %na1 step %c1 : i64 {
      llvm.store %i, %cur : i64, !llvm.ptr
      %im1 = arith.subi %i, %c1 : i64
      %ap = llvm.getelementptr %a[%im1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %ac = llvm.load %ap : !llvm.ptr -> i8
      scf.for %j = %c1 to %nb1 step %c1 : i64 {
        %jm1 = arith.subi %j, %c1 : i64
        %bp = llvm.getelementptr %b[%jm1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %bc = llvm.load %bp : !llvm.ptr -> i8
        %same = arith.cmpi eq, %ac, %bc : i8
        %cost = arith.select %same, %c0, %c1 : i64
        %up_p = llvm.getelementptr %prev[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %up = llvm.load %up_p : !llvm.ptr -> i64
        %del = arith.addi %up, %c1 : i64
        %left_p = llvm.getelementptr %cur[%jm1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %left = llvm.load %left_p : !llvm.ptr -> i64
        %ins = arith.addi %left, %c1 : i64
        %diag_p = llvm.getelementptr %prev[%jm1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %diag = llvm.load %diag_p : !llvm.ptr -> i64
        %sub = arith.addi %diag, %cost : i64
        %m1 = arith.minsi %del, %ins : i64
        %d = arith.minsi %m1, %sub : i64
        %cj = llvm.getelementptr %cur[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %d, %cj : i64, !llvm.ptr
      }
      scf.for %j = %c0 to %nb1 step %c1 : i64 {
        %cj = llvm.getelementptr %cur[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %v = llvm.load %cj : !llvm.ptr -> i64
        %pj = llvm.getelementptr %prev[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %v, %pj : i64, !llvm.ptr
      }
    }
    %lp = llvm.getelementptr %prev[%nb] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %r = llvm.load %lp : !llvm.ptr -> i64
    return %r : i64
  }

  func.func @test_levenshtein_random() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c65 = arith.constant 65 : i64
    %c101 = arith.constant 101 : i64
    %cm1 = arith.constant -1 : i64
    %pairs = arith.constant 3000 : i64
    %seed = arith.constant 7046029254386353131 : i64
    %a = llvm.alloca %c101 x i8 : (i64) -> !llvm.ptr
    %b = llvm.alloca %c101 x i8 : (i64) -> !llvm.ptr
    %r:2 = scf.for %i = %c0 to %pairs step %c1 iter_args(%x = %seed, %e = %c0) -> (i64, i64) : i64 {
      %x1 = func.call @lv_xs(%x) : (i64) -> i64
      %na = arith.remui %x1, %c65 : i64
      %x2 = func.call @lv_xs(%x1) : (i64) -> i64
      %nb = arith.remui %x2, %c101 : i64
      %x3 = func.call @lv_fill(%a, %na, %x2) : (!llvm.ptr, i64, i64) -> i64
      %x4 = func.call @lv_fill(%b, %nb, %x3) : (!llvm.ptr, i64, i64) -> i64
      %want = func.call @lv_ref(%a, %na, %b, %nb) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %g1 = llvm.call @levenshtein(%a, %na, %b, %nb) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %g2 = llvm.call @levenshtein(%b, %nb, %a, %na) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %ok1 = arith.cmpi eq, %g1, %want : i64
      %ok2 = arith.cmpi eq, %g2, %want : i64
      %ok = arith.andi %ok1, %ok2 : i1
      %e1 = arith.select %ok, %e, %c1 : i64
      scf.yield %x4, %e1 : i64, i64
    }
    %big = llvm.call @levenshtein(%a, %c65, %b, %c65) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %refused = arith.cmpi eq, %big, %cm1 : i64
    %res = arith.select %refused, %r#1, %c2 : i64
    return %res : i64
  }
}
