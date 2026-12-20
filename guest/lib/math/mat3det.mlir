// Determinant of a 3x3 i64 matrix m[9] (row-major) by cofactor expansion
// along the first row:
//   det = a (e i - f h) - b (d i - f g) + c (d h - e g)
// The 2x2 cofactors are exact in i128; each first-row product is a checked
// i128 multiply.  If some product overflows i128 in the positive direction
// only, the result is INT64_MAX; in the negative direction only, INT64_MIN;
// otherwise the (wrapping) i128 sum is clamped to [INT64_MIN, INT64_MAX].
//
// API:
//   mat3_det(m) -> i64
//
// Complexity: O(1); no state.  Consumer: render/raster.mlir (orientation
// and degeneracy of a triangle from its homogeneous vertex matrix).
module {
  func.func private @d3_clamp(%v: i128) -> i64 {
    %max = arith.constant 9223372036854775807 : i64
    %min = arith.constant -9223372036854775808 : i64
    %max128 = arith.extsi %max : i64 to i128
    %min128 = arith.extsi %min : i64 to i128
    %lo = arith.maxsi %v, %min128 : i128
    %c = arith.minsi %lo, %max128 : i128
    %r = arith.trunci %c : i128 to i64
    return %r : i64
  }

  func.func private @d3_elem(%m: !llvm.ptr, %i: i64) -> i128 {
    %p = llvm.getelementptr %m[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %p : !llvm.ptr -> i64
    %w = arith.extsi %v : i64 to i128
    return %w : i128
  }

  // x * y in i128 with overflow flag and the sign of the exact product.
  func.func private @d3_term(%x: i128, %y: i128) -> (i128, i1, i1) {
    %z = arith.constant 0 : i128
    %r = "llvm.intr.smul.with.overflow"(%x, %y) : (i128, i128) -> !llvm.struct<(i128, i1)>
    %v = llvm.extractvalue %r[0] : !llvm.struct<(i128, i1)>
    %ovf = llvm.extractvalue %r[1] : !llvm.struct<(i128, i1)>
    %xn = arith.cmpi slt, %x, %z : i128
    %yn = arith.cmpi slt, %y, %z : i128
    %neg = arith.xori %xn, %yn : i1
    return %v, %ovf, %neg : i128, i1, i1
  }

  func.func @mat3_det(%m: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %true = arith.constant true
    %max = arith.constant 9223372036854775807 : i64
    %min = arith.constant -9223372036854775808 : i64
    %a = func.call @d3_elem(%m, %c0) : (!llvm.ptr, i64) -> i128
    %b = func.call @d3_elem(%m, %c1) : (!llvm.ptr, i64) -> i128
    %c = func.call @d3_elem(%m, %c2) : (!llvm.ptr, i64) -> i128
    %d = func.call @d3_elem(%m, %c3) : (!llvm.ptr, i64) -> i128
    %e = func.call @d3_elem(%m, %c4) : (!llvm.ptr, i64) -> i128
    %f = func.call @d3_elem(%m, %c5) : (!llvm.ptr, i64) -> i128
    %g = func.call @d3_elem(%m, %c6) : (!llvm.ptr, i64) -> i128
    %h = func.call @d3_elem(%m, %c7) : (!llvm.ptr, i64) -> i128
    %i = func.call @d3_elem(%m, %c8) : (!llvm.ptr, i64) -> i128
    %ei = arith.muli %e, %i : i128
    %fh = arith.muli %f, %h : i128
    %k1 = arith.subi %ei, %fh : i128
    %di = arith.muli %d, %i : i128
    %fg = arith.muli %f, %g : i128
    %k2 = arith.subi %di, %fg : i128
    %dh = arith.muli %d, %h : i128
    %eg = arith.muli %e, %g : i128
    %k3 = arith.subi %dh, %eg : i128
    %t1, %o1, %n1 = func.call @d3_term(%a, %k1) : (i128, i128) -> (i128, i1, i1)
    %t2, %o2, %n2p = func.call @d3_term(%b, %k2) : (i128, i128) -> (i128, i1, i1)
    %t3, %o3, %n3 = func.call @d3_term(%c, %k3) : (i128, i128) -> (i128, i1, i1)
    // The middle term is subtracted: its contribution is negative when the
    // product is positive.
    %n2 = arith.xori %n2p, %true : i1
    %p1 = arith.xori %n1, %true : i1
    %p2 = arith.xori %n2, %true : i1
    %p3 = arith.xori %n3, %true : i1
    %op1 = arith.andi %o1, %p1 : i1
    %op2 = arith.andi %o2, %p2 : i1
    %op3 = arith.andi %o3, %p3 : i1
    %on1 = arith.andi %o1, %n1 : i1
    %on2 = arith.andi %o2, %n2 : i1
    %on3 = arith.andi %o3, %n3 : i1
    %opa = arith.ori %op1, %op2 : i1
    %pos = arith.ori %opa, %op3 : i1
    %ona = arith.ori %on1, %on2 : i1
    %neg = arith.ori %ona, %on3 : i1
    %npos = arith.xori %pos, %true : i1
    %nneg = arith.xori %neg, %true : i1
    %up = arith.andi %pos, %nneg : i1
    %down = arith.andi %neg, %npos : i1
    %res = scf.if %up -> (i64) {
      scf.yield %max : i64
    } else {
      %r = scf.if %down -> (i64) {
        scf.yield %min : i64
      } else {
        %s1 = arith.subi %t1, %t2 : i128
        %s2 = arith.addi %s1, %t3 : i128
        %cl = func.call @d3_clamp(%s2) : (i128) -> i64
        scf.yield %cl : i64
      }
      scf.yield %r : i64
    }
    return %res : i64
  }
}
