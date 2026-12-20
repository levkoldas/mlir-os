// Constant-time carry-less multiplication without PCLMULQDQ, for the GHASH
// (crypto/gcm.mlir) and POLYVAL (crypto/gcmsiv.mlir) cores on CPUs that
// lack the instruction (core/cpufeat.mlir CPUF_PCLMUL).
//
//   clmul64_ct(a, b) -> i128     the 127-bit carry-less product a·b in
//                                GF(2)[x], bit i = coefficient of x^i
//                                (what PCLMULQDQ computes on 64-bit lanes)
//
// Method (T. Pornin, BearSSL ghash_ctmul64, "bmul64"): each operand is
// split into four bit classes (bits 4k + i), the sixteen class products
// are ordinary integer multiplications, and masking keeps only the class
// that each XOR-sum belongs to.  Carries from one product column reach at
// most the three next bit positions, which belong to other classes, as long
// as a column sums at most 15 terms; that holds for the low 64 product bits.
// The high 64 bits come from the bit-reversed operands: rev(a)·rev(b) =
// rev127(a·b), so its low half reversed and shifted right by one is the
// high half of a·b.  Cost: 32 64-bit multiplications, no secret-dependent
// branch or memory access (integer multiplication runs in constant time on
// x86-64).
module {
  func.func private @bmul64(%x: i64, %y: i64) -> i64 {
    %m1 = arith.constant 1229782938247303441 : i64
    %m2 = arith.constant 2459565876494606882 : i64
    %m4 = arith.constant 4919131752989213764 : i64
    %m8 = arith.constant -8608480567731124088 : i64
    %x0 = arith.andi %x, %m1 : i64
    %x1 = arith.andi %x, %m2 : i64
    %x2 = arith.andi %x, %m4 : i64
    %x3 = arith.andi %x, %m8 : i64
    %y0 = arith.andi %y, %m1 : i64
    %y1 = arith.andi %y, %m2 : i64
    %y2 = arith.andi %y, %m4 : i64
    %y3 = arith.andi %y, %m8 : i64
    %a00 = arith.muli %x0, %y0 : i64
    %a13 = arith.muli %x1, %y3 : i64
    %a22 = arith.muli %x2, %y2 : i64
    %a31 = arith.muli %x3, %y1 : i64
    %a01 = arith.muli %x0, %y1 : i64
    %a10 = arith.muli %x1, %y0 : i64
    %a23 = arith.muli %x2, %y3 : i64
    %a32 = arith.muli %x3, %y2 : i64
    %a02 = arith.muli %x0, %y2 : i64
    %a11 = arith.muli %x1, %y1 : i64
    %a20 = arith.muli %x2, %y0 : i64
    %a33 = arith.muli %x3, %y3 : i64
    %a03 = arith.muli %x0, %y3 : i64
    %a12 = arith.muli %x1, %y2 : i64
    %a21 = arith.muli %x2, %y1 : i64
    %a30 = arith.muli %x3, %y0 : i64
    %z0a = arith.xori %a00, %a13 : i64
    %z0b = arith.xori %a22, %a31 : i64
    %z0c = arith.xori %z0a, %z0b : i64
    %z1a = arith.xori %a01, %a10 : i64
    %z1b = arith.xori %a23, %a32 : i64
    %z1c = arith.xori %z1a, %z1b : i64
    %z2a = arith.xori %a02, %a11 : i64
    %z2b = arith.xori %a20, %a33 : i64
    %z2c = arith.xori %z2a, %z2b : i64
    %z3a = arith.xori %a03, %a12 : i64
    %z3b = arith.xori %a21, %a30 : i64
    %z3c = arith.xori %z3a, %z3b : i64
    %z0 = arith.andi %z0c, %m1 : i64
    %z1 = arith.andi %z1c, %m2 : i64
    %z2 = arith.andi %z2c, %m4 : i64
    %z3 = arith.andi %z3c, %m8 : i64
    %r0 = arith.ori %z0, %z1 : i64
    %r1 = arith.ori %z2, %z3 : i64
    %r = arith.ori %r0, %r1 : i64
    return %r : i64
  }

  func.func @clmul64_ct(%a: i64, %b: i64) -> i128 {
    %c1 = arith.constant 1 : i64
    %s64 = arith.constant 64 : i128
    %lo = func.call @bmul64(%a, %b) : (i64, i64) -> i64
    %ar = llvm.intr.bitreverse(%a) : (i64) -> i64
    %br = llvm.intr.bitreverse(%b) : (i64) -> i64
    %hr = func.call @bmul64(%ar, %br) : (i64, i64) -> i64
    %hrr = llvm.intr.bitreverse(%hr) : (i64) -> i64
    %hi = arith.shrui %hrr, %c1 : i64
    %lw = arith.extui %lo : i64 to i128
    %hw = arith.extui %hi : i64 to i128
    %hs = arith.shli %hw, %s64 : i128
    %r = arith.ori %hs, %lw : i128
    return %r : i128
  }
}
