// Levenshtein edit distance (unit-cost insert/delete/substitute) by the
// bit-parallel algorithm of G. Myers ("A Fast Bit-Vector Algorithm for
// Approximate String Matching Based on Dynamic Programming", JACM 46(3),
// 1999) in H. Hyyrö's formulation for the global distance ("Explaining
// and Extending the Bit-parallel Approximate String Matching Algorithm of
// Myers", 2001; as in RapidFuzz's levenshtein_hyrroe2003): one column of
// the Wagner-Fischer matrix (R. A. Wagner, M. J. Fischer, JACM 21(1),
// 1974) of the shorter string p (at most 64 bytes) is kept as two bit
// vectors of vertical +1 / -1 deltas, and each byte of the other string t
// advances the whole column with a handful of word operations; the
// distance follows the delta of the column's last cell.  Peq[c], the
// positions of byte c in p, is a 256-word table on the stack.
//
// API:
//   levenshtein(a, na, b, nb) -> i64   distance between byte strings a and
//                                      b, or -1 if both are longer than
//                                      64 bytes
//
// Complexity: O(min(na, nb) + max(na, nb)) time (one word step per byte
// of the longer string), 2 KiB of stack.
module {
  func.func @levenshtein(%a: !llvm.ptr, %na: i64, %b: !llvm.ptr, %nb: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %c256 = arith.constant 256 : i64
    %c2048 = arith.constant 2048 : i64
    %cm1 = arith.constant -1 : i64
    %z8 = arith.constant 0 : i8
    // p is the shorter string, t the other one.
    %swap = arith.cmpi ugt, %na, %nb : i64
    %p = llvm.select %swap, %b, %a : i1, !llvm.ptr
    %m = arith.select %swap, %nb, %na : i64
    %t = llvm.select %swap, %a, %b : i1, !llvm.ptr
    %n = arith.select %swap, %na, %nb : i64
    %fits = arith.cmpi ule, %m, %c64 : i64
    %empty = arith.cmpi eq, %m, %c0 : i64
    cf.cond_br %fits, ^small, ^ret(%cm1 : i64)
  ^small:
    cf.cond_br %empty, ^ret(%n : i64), ^run
  ^run:
    %peq = llvm.alloca %c256 x i64 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    "llvm.intr.memset"(%peq, %z8, %c2048) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
    scf.for %i = %c0 to %m step %c1 : i64 {
      %cp = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %ch = llvm.load %cp : !llvm.ptr -> i8
      %ci = arith.extui %ch : i8 to i64
      %ep = llvm.getelementptr inbounds %peq[%ci] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %e = llvm.load %ep : !llvm.ptr -> i64
      %bit = arith.shli %c1, %i : i64
      %e1 = arith.ori %e, %bit : i64
      llvm.store %e1, %ep : i64, !llvm.ptr
    }
    %m1 = arith.subi %m, %c1 : i64
    %last = arith.shli %c1, %m1 : i64
    // (VP, VN, distance of the column's last cell)
    %r:3 = scf.for %j = %c0 to %n step %c1 iter_args(%vp = %cm1, %vn = %c0, %d = %m) -> (i64, i64, i64) : i64 {
      %cp = llvm.getelementptr %t[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %ch = llvm.load %cp : !llvm.ptr -> i8
      %ci = arith.extui %ch : i8 to i64
      %ep = llvm.getelementptr inbounds %peq[%ci] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %x = llvm.load %ep : !llvm.ptr -> i64
      %xv = arith.andi %x, %vp : i64
      %sum = arith.addi %xv, %vp : i64
      %xs = arith.xori %sum, %vp : i64
      %d0a = arith.ori %xs, %x : i64
      %d0 = arith.ori %d0a, %vn : i64
      %d0vp = arith.ori %d0, %vp : i64
      %nd0vp = arith.xori %d0vp, %cm1 : i64
      %hp = arith.ori %vn, %nd0vp : i64
      %hn = arith.andi %d0, %vp : i64
      %hpl = arith.andi %hp, %last : i64
      %hnl = arith.andi %hn, %last : i64
      %up = arith.cmpi ne, %hpl, %c0 : i64
      %down = arith.cmpi ne, %hnl, %c0 : i64
      %u = arith.extui %up : i1 to i64
      %w = arith.extui %down : i1 to i64
      %d1 = arith.addi %d, %u : i64
      %d2 = arith.subi %d1, %w : i64
      // Row 0 grows by one per column: shift a +1 delta in.
      %hps = arith.shli %hp, %c1 : i64
      %hp1 = arith.ori %hps, %c1 : i64
      %hn1 = arith.shli %hn, %c1 : i64
      %d0hp = arith.ori %d0, %hp1 : i64
      %nd0hp = arith.xori %d0hp, %cm1 : i64
      %vp1 = arith.ori %hn1, %nd0hp : i64
      %vn1 = arith.andi %hp1, %d0 : i64
      scf.yield %vp1, %vn1, %d2 : i64, i64, i64
    }
    cf.br ^ret(%r#2 : i64)
  ^ret(%res: i64):
    return %res : i64
  }
}
