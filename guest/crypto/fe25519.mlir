// Arithmetic in GF(2^255 - 19) for X25519 and Ed25519.
//
// A field element is 5 x u64 limbs (40 bytes, radix 2^51, little-endian
// limb order), value sum h_i 2^(51 i).  Every operation leaves its result
// carried (limbs < 2^52), which keeps every product of two elements below
// 2^115 in the 128-bit accumulators of fe25519_mul.  Outputs may alias
// inputs.
//
// All operations are constant-time: no branch or memory index depends on a
// limb value (fe25519_cswap/cmov use masks).  Costs: add/sub O(1); mul/sq
// 25/15 64x64->128 products; invert 254 squarings + 11 multiplications
// (Bernstein's addition chain for z^(p-2), as in ref10); pow22523 computes
// z^((p-5)/8) for square roots.  Canonical encoding follows RFC 7748 §5
// (decode ignores bit 255, encode reduces fully mod p).
module {

  func.func private @limb(%p: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    return %a : !llvm.ptr
  }

  func.func private @ld5(%p: !llvm.ptr) -> (i64, i64, i64, i64, i64) {
    %p1 = llvm.getelementptr %p[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %p2 = llvm.getelementptr %p[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %p3 = llvm.getelementptr %p[3] : (!llvm.ptr) -> !llvm.ptr, i64
    %p4 = llvm.getelementptr %p[4] : (!llvm.ptr) -> !llvm.ptr, i64
    %a0 = llvm.load %p : !llvm.ptr -> i64
    %a1 = llvm.load %p1 : !llvm.ptr -> i64
    %a2 = llvm.load %p2 : !llvm.ptr -> i64
    %a3 = llvm.load %p3 : !llvm.ptr -> i64
    %a4 = llvm.load %p4 : !llvm.ptr -> i64
    return %a0, %a1, %a2, %a3, %a4 : i64, i64, i64, i64, i64
  }

  func.func private @st5(%p: !llvm.ptr, %a0: i64, %a1: i64, %a2: i64, %a3: i64, %a4: i64) {
    %p1 = llvm.getelementptr %p[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %p2 = llvm.getelementptr %p[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %p3 = llvm.getelementptr %p[3] : (!llvm.ptr) -> !llvm.ptr, i64
    %p4 = llvm.getelementptr %p[4] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %a0, %p : i64, !llvm.ptr
    llvm.store %a1, %p1 : i64, !llvm.ptr
    llvm.store %a2, %p2 : i64, !llvm.ptr
    llvm.store %a3, %p3 : i64, !llvm.ptr
    llvm.store %a4, %p4 : i64, !llvm.ptr
    return
  }

  // One carry pass 0 -> 1 -> 2 -> 3 -> 4 -> 19 * 0.
  func.func private @carry(%a0: i64, %a1: i64, %a2: i64, %a3: i64, %a4: i64) -> (i64, i64, i64, i64, i64) {
    %m = arith.constant 2251799813685247 : i64
    %s = arith.constant 51 : i64
    %c19 = arith.constant 19 : i64
    %k0 = arith.shrui %a0, %s : i64
    %b0 = arith.andi %a0, %m : i64
    %t1 = arith.addi %a1, %k0 : i64
    %k1 = arith.shrui %t1, %s : i64
    %b1 = arith.andi %t1, %m : i64
    %t2 = arith.addi %a2, %k1 : i64
    %k2 = arith.shrui %t2, %s : i64
    %b2 = arith.andi %t2, %m : i64
    %t3 = arith.addi %a3, %k2 : i64
    %k3 = arith.shrui %t3, %s : i64
    %b3 = arith.andi %t3, %m : i64
    %t4 = arith.addi %a4, %k3 : i64
    %k4 = arith.shrui %t4, %s : i64
    %b4 = arith.andi %t4, %m : i64
    %w = arith.muli %k4, %c19 : i64
    %c0 = arith.addi %b0, %w : i64
    return %c0, %b1, %b2, %b3, %b4 : i64, i64, i64, i64, i64
  }

  func.func @fe25519_zero(%h: !llvm.ptr) {
    %z = arith.constant 0 : i64
    func.call @st5(%h, %z, %z, %z, %z, %z) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
    return
  }

  func.func @fe25519_one(%h: !llvm.ptr) {
    %z = arith.constant 0 : i64
    %o = arith.constant 1 : i64
    func.call @st5(%h, %o, %z, %z, %z, %z) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
    return
  }

  func.func @fe25519_copy(%h: !llvm.ptr, %f: !llvm.ptr) {
    %a:5 = func.call @ld5(%f) : (!llvm.ptr) -> (i64, i64, i64, i64, i64)
    func.call @st5(%h, %a#0, %a#1, %a#2, %a#3, %a#4) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
    return
  }

  // h = s[0..32) little-endian, bit 255 ignored.
  func.func @fe25519_frombytes(%h: !llvm.ptr, %s: !llvm.ptr) {
    %m = arith.constant 2251799813685247 : i64
    %c12 = arith.constant 12 : i64
    %c13 = arith.constant 13 : i64
    %c25 = arith.constant 25 : i64
    %c26 = arith.constant 26 : i64
    %c38 = arith.constant 38 : i64
    %c39 = arith.constant 39 : i64
    %c51 = arith.constant 51 : i64
    %p1 = llvm.getelementptr %s[8] : (!llvm.ptr) -> !llvm.ptr, i8
    %p2 = llvm.getelementptr %s[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %p3 = llvm.getelementptr %s[24] : (!llvm.ptr) -> !llvm.ptr, i8
    %w0 = llvm.load %s {alignment = 1 : i64} : !llvm.ptr -> i64
    %w1 = llvm.load %p1 {alignment = 1 : i64} : !llvm.ptr -> i64
    %w2 = llvm.load %p2 {alignment = 1 : i64} : !llvm.ptr -> i64
    %w3 = llvm.load %p3 {alignment = 1 : i64} : !llvm.ptr -> i64
    %h0 = arith.andi %w0, %m : i64
    %a1 = arith.shrui %w0, %c51 : i64
    %b1 = arith.shli %w1, %c13 : i64
    %o1 = arith.ori %a1, %b1 : i64
    %h1 = arith.andi %o1, %m : i64
    %a2 = arith.shrui %w1, %c38 : i64
    %b2 = arith.shli %w2, %c26 : i64
    %o2 = arith.ori %a2, %b2 : i64
    %h2 = arith.andi %o2, %m : i64
    %a3 = arith.shrui %w2, %c25 : i64
    %b3 = arith.shli %w3, %c39 : i64
    %o3 = arith.ori %a3, %b3 : i64
    %h3 = arith.andi %o3, %m : i64
    %a4 = arith.shrui %w3, %c12 : i64
    %h4 = arith.andi %a4, %m : i64
    func.call @st5(%h, %h0, %h1, %h2, %h3, %h4) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
    return
  }

  // s[0..32) = h mod p, canonical (curve25519-donna fcontract).
  func.func @fe25519_tobytes(%s: !llvm.ptr, %h: !llvm.ptr) {
    %m = arith.constant 2251799813685247 : i64
    %m19 = arith.constant 2251799813685229 : i64
    %c12 = arith.constant 12 : i64
    %c13 = arith.constant 13 : i64
    %c19 = arith.constant 19 : i64
    %c25 = arith.constant 25 : i64
    %c26 = arith.constant 26 : i64
    %c38 = arith.constant 38 : i64
    %c39 = arith.constant 39 : i64
    %c51 = arith.constant 51 : i64
    %a:5 = func.call @ld5(%h) : (!llvm.ptr) -> (i64, i64, i64, i64, i64)
    %b:5 = func.call @carry(%a#0, %a#1, %a#2, %a#3, %a#4) : (i64, i64, i64, i64, i64) -> (i64, i64, i64, i64, i64)
    %c:5 = func.call @carry(%b#0, %b#1, %b#2, %b#3, %b#4) : (i64, i64, i64, i64, i64) -> (i64, i64, i64, i64, i64)
    // now 0 <= value < 2^255, limbs < 2^51; add 19 and carry once more
    %c0p = arith.addi %c#0, %c19 : i64
    %d:5 = func.call @carry(%c0p, %c#1, %c#2, %c#3, %c#4) : (i64, i64, i64, i64, i64) -> (i64, i64, i64, i64, i64)
    // value + 19 in [19, 2^255 + 18]; add 2^255 - 19 and drop bit 255
    %e0 = arith.addi %d#0, %m19 : i64
    %e1 = arith.addi %d#1, %m : i64
    %e2 = arith.addi %d#2, %m : i64
    %e3 = arith.addi %d#3, %m : i64
    %e4 = arith.addi %d#4, %m : i64
    %k0 = arith.shrui %e0, %c51 : i64
    %f0 = arith.andi %e0, %m : i64
    %t1 = arith.addi %e1, %k0 : i64
    %k1 = arith.shrui %t1, %c51 : i64
    %f1 = arith.andi %t1, %m : i64
    %t2 = arith.addi %e2, %k1 : i64
    %k2 = arith.shrui %t2, %c51 : i64
    %f2 = arith.andi %t2, %m : i64
    %t3 = arith.addi %e3, %k2 : i64
    %k3 = arith.shrui %t3, %c51 : i64
    %f3 = arith.andi %t3, %m : i64
    %t4 = arith.addi %e4, %k3 : i64
    %f4 = arith.andi %t4, %m : i64
    %x1 = arith.shli %f1, %c51 : i64
    %w0 = arith.ori %f0, %x1 : i64
    %y1 = arith.shrui %f1, %c13 : i64
    %x2 = arith.shli %f2, %c38 : i64
    %w1 = arith.ori %y1, %x2 : i64
    %y2 = arith.shrui %f2, %c26 : i64
    %x3 = arith.shli %f3, %c25 : i64
    %w2 = arith.ori %y2, %x3 : i64
    %y3 = arith.shrui %f3, %c39 : i64
    %x4 = arith.shli %f4, %c12 : i64
    %w3 = arith.ori %y3, %x4 : i64
    %p1 = llvm.getelementptr %s[8] : (!llvm.ptr) -> !llvm.ptr, i8
    %p2 = llvm.getelementptr %s[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %p3 = llvm.getelementptr %s[24] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %w0, %s {alignment = 1 : i64} : i64, !llvm.ptr
    llvm.store %w1, %p1 {alignment = 1 : i64} : i64, !llvm.ptr
    llvm.store %w2, %p2 {alignment = 1 : i64} : i64, !llvm.ptr
    llvm.store %w3, %p3 {alignment = 1 : i64} : i64, !llvm.ptr
    return
  }

  func.func @fe25519_add(%h: !llvm.ptr, %f: !llvm.ptr, %g: !llvm.ptr) {
    %a:5 = func.call @ld5(%f) : (!llvm.ptr) -> (i64, i64, i64, i64, i64)
    %b:5 = func.call @ld5(%g) : (!llvm.ptr) -> (i64, i64, i64, i64, i64)
    %s0 = arith.addi %a#0, %b#0 : i64
    %s1 = arith.addi %a#1, %b#1 : i64
    %s2 = arith.addi %a#2, %b#2 : i64
    %s3 = arith.addi %a#3, %b#3 : i64
    %s4 = arith.addi %a#4, %b#4 : i64
    %c:5 = func.call @carry(%s0, %s1, %s2, %s3, %s4) : (i64, i64, i64, i64, i64) -> (i64, i64, i64, i64, i64)
    func.call @st5(%h, %c#0, %c#1, %c#2, %c#3, %c#4) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
    return
  }

  // h = f - g + 4p (keeps every limb non-negative for carried inputs).
  func.func @fe25519_sub(%h: !llvm.ptr, %f: !llvm.ptr, %g: !llvm.ptr) {
    %p0 = arith.constant 9007199254740916 : i64
    %pi = arith.constant 9007199254740988 : i64
    %a:5 = func.call @ld5(%f) : (!llvm.ptr) -> (i64, i64, i64, i64, i64)
    %b:5 = func.call @ld5(%g) : (!llvm.ptr) -> (i64, i64, i64, i64, i64)
    %t0 = arith.addi %a#0, %p0 : i64
    %t1 = arith.addi %a#1, %pi : i64
    %t2 = arith.addi %a#2, %pi : i64
    %t3 = arith.addi %a#3, %pi : i64
    %t4 = arith.addi %a#4, %pi : i64
    %s0 = arith.subi %t0, %b#0 : i64
    %s1 = arith.subi %t1, %b#1 : i64
    %s2 = arith.subi %t2, %b#2 : i64
    %s3 = arith.subi %t3, %b#3 : i64
    %s4 = arith.subi %t4, %b#4 : i64
    %c:5 = func.call @carry(%s0, %s1, %s2, %s3, %s4) : (i64, i64, i64, i64, i64) -> (i64, i64, i64, i64, i64)
    func.call @st5(%h, %c#0, %c#1, %c#2, %c#3, %c#4) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
    return
  }

  func.func @fe25519_neg(%h: !llvm.ptr, %f: !llvm.ptr) {
    %n1 = arith.constant 1 : i32
    %z = llvm.alloca %n1 x !llvm.array<5 x i64> {alignment = 8 : i64} : (i32) -> !llvm.ptr
    func.call @fe25519_zero(%z) : (!llvm.ptr) -> ()
    func.call @fe25519_sub(%h, %z, %f) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    return
  }

  func.func private @mul64(%a: i64, %b: i64) -> i128 {
    %x = arith.extui %a : i64 to i128
    %y = arith.extui %b : i64 to i128
    %m = arith.muli %x, %y : i128
    return %m : i128
  }

  // Reduces five 128-bit column sums (already folded by 19) to limbs.
  func.func private @reduce128(%r0: i128, %r1: i128, %r2: i128, %r3: i128, %r4: i128) -> (i64, i64, i64, i64, i64) {
    %m = arith.constant 2251799813685247 : i64
    %s = arith.constant 51 : i128
    %c19 = arith.constant 19 : i64
    %c51 = arith.constant 51 : i64
    %k0 = arith.shrui %r0, %s : i128
    %l0 = arith.trunci %r0 : i128 to i64
    %b0 = arith.andi %l0, %m : i64
    %t1 = arith.addi %r1, %k0 : i128
    %k1 = arith.shrui %t1, %s : i128
    %l1 = arith.trunci %t1 : i128 to i64
    %b1 = arith.andi %l1, %m : i64
    %t2 = arith.addi %r2, %k1 : i128
    %k2 = arith.shrui %t2, %s : i128
    %l2 = arith.trunci %t2 : i128 to i64
    %b2 = arith.andi %l2, %m : i64
    %t3 = arith.addi %r3, %k2 : i128
    %k3 = arith.shrui %t3, %s : i128
    %l3 = arith.trunci %t3 : i128 to i64
    %b3 = arith.andi %l3, %m : i64
    %t4 = arith.addi %r4, %k3 : i128
    %k4 = arith.shrui %t4, %s : i128
    %l4 = arith.trunci %t4 : i128 to i64
    %b4 = arith.andi %l4, %m : i64
    %k4l = arith.trunci %k4 : i128 to i64
    %w = arith.muli %k4l, %c19 : i64
    %c0 = arith.addi %b0, %w : i64
    %k5 = arith.shrui %c0, %c51 : i64
    %d0 = arith.andi %c0, %m : i64
    %d1 = arith.addi %b1, %k5 : i64
    return %d0, %d1, %b2, %b3, %b4 : i64, i64, i64, i64, i64
  }

  func.func @fe25519_mul(%h: !llvm.ptr, %f: !llvm.ptr, %g: !llvm.ptr) {
    %c19 = arith.constant 19 : i64
    %a:5 = func.call @ld5(%f) : (!llvm.ptr) -> (i64, i64, i64, i64, i64)
    %b:5 = func.call @ld5(%g) : (!llvm.ptr) -> (i64, i64, i64, i64, i64)
    %b1t = arith.muli %b#1, %c19 : i64
    %b2t = arith.muli %b#2, %c19 : i64
    %b3t = arith.muli %b#3, %c19 : i64
    %b4t = arith.muli %b#4, %c19 : i64
    // r0 = a0b0 + 19(a1b4 + a2b3 + a3b2 + a4b1)
    %m00 = func.call @mul64(%a#0, %b#0) : (i64, i64) -> i128
    %m14 = func.call @mul64(%a#1, %b4t) : (i64, i64) -> i128
    %m23 = func.call @mul64(%a#2, %b3t) : (i64, i64) -> i128
    %m32 = func.call @mul64(%a#3, %b2t) : (i64, i64) -> i128
    %m41 = func.call @mul64(%a#4, %b1t) : (i64, i64) -> i128
    %r0a = arith.addi %m00, %m14 : i128
    %r0b = arith.addi %r0a, %m23 : i128
    %r0c = arith.addi %r0b, %m32 : i128
    %r0 = arith.addi %r0c, %m41 : i128
    // r1 = a0b1 + a1b0 + 19(a2b4 + a3b3 + a4b2)
    %n01 = func.call @mul64(%a#0, %b#1) : (i64, i64) -> i128
    %n10 = func.call @mul64(%a#1, %b#0) : (i64, i64) -> i128
    %n24 = func.call @mul64(%a#2, %b4t) : (i64, i64) -> i128
    %n33 = func.call @mul64(%a#3, %b3t) : (i64, i64) -> i128
    %n42 = func.call @mul64(%a#4, %b2t) : (i64, i64) -> i128
    %r1a = arith.addi %n01, %n10 : i128
    %r1b = arith.addi %r1a, %n24 : i128
    %r1c = arith.addi %r1b, %n33 : i128
    %r1 = arith.addi %r1c, %n42 : i128
    // r2 = a0b2 + a1b1 + a2b0 + 19(a3b4 + a4b3)
    %o02 = func.call @mul64(%a#0, %b#2) : (i64, i64) -> i128
    %o11 = func.call @mul64(%a#1, %b#1) : (i64, i64) -> i128
    %o20 = func.call @mul64(%a#2, %b#0) : (i64, i64) -> i128
    %o34 = func.call @mul64(%a#3, %b4t) : (i64, i64) -> i128
    %o43 = func.call @mul64(%a#4, %b3t) : (i64, i64) -> i128
    %r2a = arith.addi %o02, %o11 : i128
    %r2b = arith.addi %r2a, %o20 : i128
    %r2c = arith.addi %r2b, %o34 : i128
    %r2 = arith.addi %r2c, %o43 : i128
    // r3 = a0b3 + a1b2 + a2b1 + a3b0 + 19 a4b4
    %p03 = func.call @mul64(%a#0, %b#3) : (i64, i64) -> i128
    %p12 = func.call @mul64(%a#1, %b#2) : (i64, i64) -> i128
    %p21 = func.call @mul64(%a#2, %b#1) : (i64, i64) -> i128
    %p30 = func.call @mul64(%a#3, %b#0) : (i64, i64) -> i128
    %p44 = func.call @mul64(%a#4, %b4t) : (i64, i64) -> i128
    %r3a = arith.addi %p03, %p12 : i128
    %r3b = arith.addi %r3a, %p21 : i128
    %r3c = arith.addi %r3b, %p30 : i128
    %r3 = arith.addi %r3c, %p44 : i128
    // r4 = a0b4 + a1b3 + a2b2 + a3b1 + a4b0
    %q04 = func.call @mul64(%a#0, %b#4) : (i64, i64) -> i128
    %q13 = func.call @mul64(%a#1, %b#3) : (i64, i64) -> i128
    %q22 = func.call @mul64(%a#2, %b#2) : (i64, i64) -> i128
    %q31 = func.call @mul64(%a#3, %b#1) : (i64, i64) -> i128
    %q40 = func.call @mul64(%a#4, %b#0) : (i64, i64) -> i128
    %r4a = arith.addi %q04, %q13 : i128
    %r4b = arith.addi %r4a, %q22 : i128
    %r4c = arith.addi %r4b, %q31 : i128
    %r4 = arith.addi %r4c, %q40 : i128
    %d:5 = func.call @reduce128(%r0, %r1, %r2, %r3, %r4) : (i128, i128, i128, i128, i128) -> (i64, i64, i64, i64, i64)
    func.call @st5(%h, %d#0, %d#1, %d#2, %d#3, %d#4) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
    return
  }

  func.func @fe25519_sq(%h: !llvm.ptr, %f: !llvm.ptr) {
    %c2 = arith.constant 2 : i64
    %c19 = arith.constant 19 : i64
    %c38 = arith.constant 38 : i64
    %a:5 = func.call @ld5(%f) : (!llvm.ptr) -> (i64, i64, i64, i64, i64)
    %d0 = arith.muli %a#0, %c2 : i64
    %d1 = arith.muli %a#1, %c2 : i64
    %a1t = arith.muli %a#1, %c38 : i64
    %a2t = arith.muli %a#2, %c38 : i64
    %a3t = arith.muli %a#3, %c38 : i64
    %a3n = arith.muli %a#3, %c19 : i64
    %a4n = arith.muli %a#4, %c19 : i64
    // r0 = a0^2 + 38(a1a4 + a2a3)
    %x0 = func.call @mul64(%a#0, %a#0) : (i64, i64) -> i128
    %x1 = func.call @mul64(%a1t, %a#4) : (i64, i64) -> i128
    %x2 = func.call @mul64(%a2t, %a#3) : (i64, i64) -> i128
    %r0a = arith.addi %x0, %x1 : i128
    %r0 = arith.addi %r0a, %x2 : i128
    // r1 = 2a0a1 + 38 a2a4 + 19 a3^2
    %y0 = func.call @mul64(%d0, %a#1) : (i64, i64) -> i128
    %y1 = func.call @mul64(%a2t, %a#4) : (i64, i64) -> i128
    %y2 = func.call @mul64(%a3n, %a#3) : (i64, i64) -> i128
    %r1a = arith.addi %y0, %y1 : i128
    %r1 = arith.addi %r1a, %y2 : i128
    // r2 = 2a0a2 + a1^2 + 38 a3a4
    %z0 = func.call @mul64(%d0, %a#2) : (i64, i64) -> i128
    %z1 = func.call @mul64(%a#1, %a#1) : (i64, i64) -> i128
    %z2 = func.call @mul64(%a3t, %a#4) : (i64, i64) -> i128
    %r2a = arith.addi %z0, %z1 : i128
    %r2 = arith.addi %r2a, %z2 : i128
    // r3 = 2a0a3 + 2a1a2 + 19 a4^2
    %u0 = func.call @mul64(%d0, %a#3) : (i64, i64) -> i128
    %u1 = func.call @mul64(%d1, %a#2) : (i64, i64) -> i128
    %u2 = func.call @mul64(%a4n, %a#4) : (i64, i64) -> i128
    %r3a = arith.addi %u0, %u1 : i128
    %r3 = arith.addi %r3a, %u2 : i128
    // r4 = 2a0a4 + 2a1a3 + a2^2
    %v0 = func.call @mul64(%d0, %a#4) : (i64, i64) -> i128
    %v1 = func.call @mul64(%d1, %a#3) : (i64, i64) -> i128
    %v2 = func.call @mul64(%a#2, %a#2) : (i64, i64) -> i128
    %r4a = arith.addi %v0, %v1 : i128
    %r4 = arith.addi %r4a, %v2 : i128
    %d:5 = func.call @reduce128(%r0, %r1, %r2, %r3, %r4) : (i128, i128, i128, i128, i128) -> (i64, i64, i64, i64, i64)
    func.call @st5(%h, %d#0, %d#1, %d#2, %d#3, %d#4) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
    return
  }

  // h = f^(2^n), n >= 1
  func.func @fe25519_sqn(%h: !llvm.ptr, %f: !llvm.ptr, %n: i64) {
    %c1 = arith.constant 1 : i64
    func.call @fe25519_sq(%h, %f) : (!llvm.ptr, !llvm.ptr) -> ()
    scf.for %i = %c1 to %n step %c1 : i64 {
      func.call @fe25519_sq(%h, %h) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    return
  }

  // h = f * k for k < 2^32 (e.g. a24 = 121665); columns stay below 2^84.
  func.func @fe25519_mul_small(%h: !llvm.ptr, %f: !llvm.ptr, %k: i64) {
    %a:5 = func.call @ld5(%f) : (!llvm.ptr) -> (i64, i64, i64, i64, i64)
    %m0 = func.call @mul64(%a#0, %k) : (i64, i64) -> i128
    %m1 = func.call @mul64(%a#1, %k) : (i64, i64) -> i128
    %m2 = func.call @mul64(%a#2, %k) : (i64, i64) -> i128
    %m3 = func.call @mul64(%a#3, %k) : (i64, i64) -> i128
    %m4 = func.call @mul64(%a#4, %k) : (i64, i64) -> i128
    %d:5 = func.call @reduce128(%m0, %m1, %m2, %m3, %m4) : (i128, i128, i128, i128, i128) -> (i64, i64, i64, i64, i64)
    func.call @st5(%h, %d#0, %d#1, %d#2, %d#3, %d#4) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
    return
  }

  // Shared prefix of invert and pow22523: t0 = z^11, t1 = z^(2^250 - 1).
  func.func private @pow_chain(%t0: !llvm.ptr, %t1: !llvm.ptr, %z: !llvm.ptr) {
    %c2 = arith.constant 2 : i64
    %c5 = arith.constant 5 : i64
    %c10 = arith.constant 10 : i64
    %c20 = arith.constant 20 : i64
    %c50 = arith.constant 50 : i64
    %c100 = arith.constant 100 : i64
    %n1 = arith.constant 1 : i32
    %t2 = llvm.alloca %n1 x !llvm.array<5 x i64> {alignment = 8 : i64} : (i32) -> !llvm.ptr
    %t3 = llvm.alloca %n1 x !llvm.array<5 x i64> {alignment = 8 : i64} : (i32) -> !llvm.ptr
    %t4 = llvm.alloca %n1 x !llvm.array<5 x i64> {alignment = 8 : i64} : (i32) -> !llvm.ptr
    func.call @fe25519_sq(%t0, %z) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @fe25519_sqn(%t2, %t0, %c2) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @fe25519_mul(%t2, %t2, %z) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    func.call @fe25519_mul(%t0, %t0, %t2) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    func.call @fe25519_sq(%t3, %t0) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @fe25519_mul(%t2, %t2, %t3) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    // t2 = z^(2^5 - 1)
    func.call @fe25519_sqn(%t3, %t2, %c5) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @fe25519_mul(%t2, %t3, %t2) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    // t2 = z^(2^10 - 1)
    func.call @fe25519_sqn(%t3, %t2, %c10) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @fe25519_mul(%t3, %t3, %t2) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    // t3 = z^(2^20 - 1)
    func.call @fe25519_sqn(%t4, %t3, %c20) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @fe25519_mul(%t3, %t4, %t3) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    // t3 = z^(2^40 - 1)
    func.call @fe25519_sqn(%t3, %t3, %c10) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @fe25519_mul(%t2, %t3, %t2) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    // t2 = z^(2^50 - 1)
    func.call @fe25519_sqn(%t3, %t2, %c50) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @fe25519_mul(%t3, %t3, %t2) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    // t3 = z^(2^100 - 1)
    func.call @fe25519_sqn(%t4, %t3, %c100) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @fe25519_mul(%t3, %t4, %t3) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    // t3 = z^(2^200 - 1)
    func.call @fe25519_sqn(%t3, %t3, %c50) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @fe25519_mul(%t1, %t3, %t2) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    return
  }

  // h = z^(p - 2) = z^(2^255 - 21) = 1/z (0 for z = 0).
  func.func @fe25519_invert(%h: !llvm.ptr, %z: !llvm.ptr) {
    %c5 = arith.constant 5 : i64
    %n1 = arith.constant 1 : i32
    %t0 = llvm.alloca %n1 x !llvm.array<5 x i64> {alignment = 8 : i64} : (i32) -> !llvm.ptr
    %t1 = llvm.alloca %n1 x !llvm.array<5 x i64> {alignment = 8 : i64} : (i32) -> !llvm.ptr
    func.call @pow_chain(%t0, %t1, %z) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    func.call @fe25519_sqn(%t1, %t1, %c5) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @fe25519_mul(%h, %t1, %t0) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    return
  }

  // h = z^((p - 5) / 8) = z^(2^252 - 3).
  func.func @fe25519_pow22523(%h: !llvm.ptr, %z: !llvm.ptr) {
    %c2 = arith.constant 2 : i64
    %n1 = arith.constant 1 : i32
    %t0 = llvm.alloca %n1 x !llvm.array<5 x i64> {alignment = 8 : i64} : (i32) -> !llvm.ptr
    %t1 = llvm.alloca %n1 x !llvm.array<5 x i64> {alignment = 8 : i64} : (i32) -> !llvm.ptr
    func.call @pow_chain(%t0, %t1, %z) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    func.call @fe25519_sqn(%t1, %t1, %c2) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @fe25519_mul(%h, %t1, %z) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    return
  }

  // Swaps f and g when b = 1 (b in {0, 1}), by mask.
  func.func @fe25519_cswap(%f: !llvm.ptr, %g: !llvm.ptr, %b: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %bb = native.value_barrier %b : i64
    %mask = arith.subi %c0, %bb : i64
    scf.for %i = %c0 to %c5 step %c1 : i64 {
      %pf = func.call @limb(%f, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %pg = func.call @limb(%g, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %x = llvm.load %pf : !llvm.ptr -> i64
      %y = llvm.load %pg : !llvm.ptr -> i64
      %d = arith.xori %x, %y : i64
      %t = arith.andi %d, %mask : i64
      %x1 = arith.xori %x, %t : i64
      %y1 = arith.xori %y, %t : i64
      llvm.store %x1, %pf : i64, !llvm.ptr
      llvm.store %y1, %pg : i64, !llvm.ptr
    }
    return
  }

  // f = g when b = 1 (b in {0, 1}), by mask.
  func.func @fe25519_cmov(%f: !llvm.ptr, %g: !llvm.ptr, %b: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %bb = native.value_barrier %b : i64
    %mask = arith.subi %c0, %bb : i64
    scf.for %i = %c0 to %c5 step %c1 : i64 {
      %pf = func.call @limb(%f, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %pg = func.call @limb(%g, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %x = llvm.load %pf : !llvm.ptr -> i64
      %y = llvm.load %pg : !llvm.ptr -> i64
      %d = arith.xori %x, %y : i64
      %t = arith.andi %d, %mask : i64
      %x1 = arith.xori %x, %t : i64
      llvm.store %x1, %pf : i64, !llvm.ptr
    }
    return
  }

  // Bit 0 of the canonical encoding ("negative" in RFC 8032 terms).
  func.func @fe25519_isodd(%f: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %n1 = arith.constant 1 : i32
    %s = llvm.alloca %n1 x !llvm.array<32 x i8> {alignment = 8 : i64} : (i32) -> !llvm.ptr
    func.call @fe25519_tobytes(%s, %f) : (!llvm.ptr, !llvm.ptr) -> ()
    %w = llvm.load %s : !llvm.ptr -> i64
    %b = arith.andi %w, %c1 : i64
    return %b : i64
  }

  // 1 if f = 0 mod p, else 0 (constant-time).
  func.func @fe25519_iszero(%f: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c63 = arith.constant 63 : i64
    %n1 = arith.constant 1 : i32
    %s = llvm.alloca %n1 x !llvm.array<4 x i64> {alignment = 8 : i64} : (i32) -> !llvm.ptr
    func.call @fe25519_tobytes(%s, %f) : (!llvm.ptr, !llvm.ptr) -> ()
    %acc = scf.for %i = %c0 to %c4 step %c1 iter_args(%a = %c0) -> (i64) : i64 {
      %p = func.call @limb(%s, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %w = llvm.load %p : !llvm.ptr -> i64
      %o = arith.ori %a, %w : i64
      scf.yield %o : i64
    }
    // (acc | -acc) has bit 63 set iff acc != 0
    %neg = arith.subi %c0, %acc : i64
    %or = arith.ori %acc, %neg : i64
    %top = arith.shrui %or, %c63 : i64
    %r = arith.xori %top, %c1 : i64
    return %r : i64
  }
}
