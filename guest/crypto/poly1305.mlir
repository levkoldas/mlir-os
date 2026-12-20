// Poly1305 one-time authenticator (RFC 8439 §2.5).
//
// Arithmetic modulo 2^130 - 5 with three limbs of 44/44/42 bits and
// 64x64->128-bit products, following poly1305-donna-64 (A. Moon); the final
// reduction selects h or h - p with a mask, not a branch.  On AVX2, runs of
// 16 blocks or more go four at a time in 26-bit limbs (poly_blocks4, Goll
// and Gueron, ITNG 2015) with r^1..r^4 computed on the first such run.
// O(n) time; no branch or index depends on the key or the message.
//
// Streaming state: layout.struct @poly1305_state (guest/layout/poly1305.mlir,
// 192 bytes, 8-byte aligned).
//
//   poly1305_init(st, key)          32-byte one-time key r || s
//   poly1305_update(st, msg, len)
//   poly1305_pad16(st)              zero-pad a pending partial block to 16
//                                   bytes and absorb it (AEAD construction)
//   poly1305_final(st, tag)         16-byte tag; the state is wiped
module {
  llvm.func @ct_wipe(!llvm.ptr, i64)
  func.func private @crypto_avx2() -> i1

  func.func private @mul(%a: i64, %b: i64) -> i128 {
    %wa = arith.extui %a : i64 to i128
    %wb = arith.extui %b : i64 to i128
    %p = arith.muli %wa, %wb : i128
    return %p : i128
  }

  func.func @poly1305_init(%st: !llvm.ptr, %key: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %k1p = llvm.getelementptr %key[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %k2p = llvm.getelementptr %key[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %k3p = llvm.getelementptr %key[3] : (!llvm.ptr) -> !llvm.ptr, i64
    %t0 = llvm.load %key {alignment = 1 : i64} : !llvm.ptr -> i64
    %t1 = llvm.load %k1p {alignment = 1 : i64} : !llvm.ptr -> i64
    %p0 = llvm.load %k2p {alignment = 1 : i64} : !llvm.ptr -> i64
    %p1 = llvm.load %k3p {alignment = 1 : i64} : !llvm.ptr -> i64
    // r &= 0x0ffffffc0ffffffc0ffffffc0fffffff, split 44/44/42.
    %m0 = arith.constant 17575274610687 : i64
    %m1 = arith.constant 17592181915647 : i64
    %m2 = arith.constant 68719475727 : i64
    %s20 = arith.constant 20 : i64
    %s24 = arith.constant 24 : i64
    %s44 = arith.constant 44 : i64
    %r0 = arith.andi %t0, %m0 : i64
    %a = arith.shrui %t0, %s44 : i64
    %b = arith.shli %t1, %s20 : i64
    %ab = arith.ori %a, %b : i64
    %r1 = arith.andi %ab, %m1 : i64
    %t1s = arith.shrui %t1, %s24 : i64
    %r2 = arith.andi %t1s, %m2 : i64
    %v20 = arith.constant 20 : i64
    %q1 = arith.muli %r1, %v20 : i64
    %q2 = arith.muli %r2, %v20 : i64
    layout.store %r0, %st, @poly1305_state::@r0 : i64, !llvm.ptr
    layout.store %r1, %st, @poly1305_state::@r1 : i64, !llvm.ptr
    layout.store %r2, %st, @poly1305_state::@r2 : i64, !llvm.ptr
    layout.store %q1, %st, @poly1305_state::@s1 : i64, !llvm.ptr
    layout.store %q2, %st, @poly1305_state::@s2 : i64, !llvm.ptr
    layout.store %c0, %st, @poly1305_state::@h0 : i64, !llvm.ptr
    layout.store %c0, %st, @poly1305_state::@h1 : i64, !llvm.ptr
    layout.store %c0, %st, @poly1305_state::@h2 : i64, !llvm.ptr
    layout.store %p0, %st, @poly1305_state::@pad0 : i64, !llvm.ptr
    layout.store %p1, %st, @poly1305_state::@pad1 : i64, !llvm.ptr
    layout.store %c0, %st, @poly1305_state::@pending : i64, !llvm.ptr
    layout.store %c0, %st, @poly1305_state::@rpow_ok : i64, !llvm.ptr
    return
  }

  // Absorbs len bytes (a multiple of 16) of whole blocks; hibit is 2^40
  // for message blocks (the appended 1 bit), 0 for the 0x01-padded final.
  func.func private @poly_blocks(%st: !llvm.ptr, %m: !llvm.ptr, %len: i64, %hibit: i64) {
    %c0 = arith.constant 0 : i64
    %c16 = arith.constant 16 : i64
    %r0 = layout.load %st, @poly1305_state::@r0 : !llvm.ptr -> i64
    %r1 = layout.load %st, @poly1305_state::@r1 : !llvm.ptr -> i64
    %r2 = layout.load %st, @poly1305_state::@r2 : !llvm.ptr -> i64
    %q1 = layout.load %st, @poly1305_state::@s1 : !llvm.ptr -> i64
    %q2 = layout.load %st, @poly1305_state::@s2 : !llvm.ptr -> i64
    %h0i = layout.load %st, @poly1305_state::@h0 : !llvm.ptr -> i64
    %h1i = layout.load %st, @poly1305_state::@h1 : !llvm.ptr -> i64
    %h2i = layout.load %st, @poly1305_state::@h2 : !llvm.ptr -> i64
    %m44 = arith.constant 17592186044415 : i64
    %m42 = arith.constant 4398046511103 : i64
    %s20 = arith.constant 20 : i64
    %s24 = arith.constant 24 : i64
    %s44 = arith.constant 44 : i64
    %h:3 = scf.for %off = %c0 to %len step %c16 iter_args(%h0 = %h0i, %h1 = %h1i, %h2 = %h2i) -> (i64, i64, i64) : i64 {
      %p = llvm.getelementptr %m[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %p8 = llvm.getelementptr %p[8] : (!llvm.ptr) -> !llvm.ptr, i8
      %t0 = llvm.load %p {alignment = 1 : i64} : !llvm.ptr -> i64
      %t1 = llvm.load %p8 {alignment = 1 : i64} : !llvm.ptr -> i64
      %l0 = arith.andi %t0, %m44 : i64
      %a0 = arith.addi %h0, %l0 : i64
      %ua = arith.shrui %t0, %s44 : i64
      %ub = arith.shli %t1, %s20 : i64
      %uab = arith.ori %ua, %ub : i64
      %l1 = arith.andi %uab, %m44 : i64
      %a1 = arith.addi %h1, %l1 : i64
      %va = arith.shrui %t1, %s24 : i64
      %vb = arith.andi %va, %m42 : i64
      %l2 = arith.ori %vb, %hibit : i64
      %a2 = arith.addi %h2, %l2 : i64
      %n:3 = func.call @mul44(%a0, %a1, %a2, %r0, %r1, %r2, %q1, %q2) : (i64, i64, i64, i64, i64, i64, i64, i64) -> (i64, i64, i64)
      scf.yield %n#0, %n#1, %n#2 : i64, i64, i64
    }
    layout.store %h#0, %st, @poly1305_state::@h0 : i64, !llvm.ptr
    layout.store %h#1, %st, @poly1305_state::@h1 : i64, !llvm.ptr
    layout.store %h#2, %st, @poly1305_state::@h2 : i64, !llvm.ptr
    return
  }

  // a r mod 2^130 - 5 with partial carries (2^130 = 5 folds into
  // s1 = 20 r1, s2 = 20 r2): a0, a1 < 2^45, a2 < 2^43 in; n0, n2 below
  // 2^44, 2^42 and n1 below 2^44 + 2^20 out.
  func.func private @mul44(%a0: i64, %a1: i64, %a2: i64, %r0: i64, %r1: i64, %r2: i64, %q1: i64, %q2: i64) -> (i64, i64, i64) {
    %c5 = arith.constant 5 : i64
    %m44 = arith.constant 17592186044415 : i64
    %m42 = arith.constant 4398046511103 : i64
    %s44 = arith.constant 44 : i64
    %w42 = arith.constant 42 : i128
    %w44 = arith.constant 44 : i128
    %d00 = func.call @mul(%a0, %r0) : (i64, i64) -> i128
    %d01 = func.call @mul(%a1, %q2) : (i64, i64) -> i128
    %d02 = func.call @mul(%a2, %q1) : (i64, i64) -> i128
    %d10 = func.call @mul(%a0, %r1) : (i64, i64) -> i128
    %d11 = func.call @mul(%a1, %r0) : (i64, i64) -> i128
    %d12 = func.call @mul(%a2, %q2) : (i64, i64) -> i128
    %d20 = func.call @mul(%a0, %r2) : (i64, i64) -> i128
    %d21 = func.call @mul(%a1, %r1) : (i64, i64) -> i128
    %d22 = func.call @mul(%a2, %r0) : (i64, i64) -> i128
    %e0a = arith.addi %d00, %d01 : i128
    %d0 = arith.addi %e0a, %d02 : i128
    %e1a = arith.addi %d10, %d11 : i128
    %d1 = arith.addi %e1a, %d12 : i128
    %e2a = arith.addi %d20, %d21 : i128
    %d2 = arith.addi %e2a, %d22 : i128
    %c0w = arith.shrui %d0, %w44 : i128
    %d0t = arith.trunci %d0 : i128 to i64
    %n0 = arith.andi %d0t, %m44 : i64
    %d1c = arith.addi %d1, %c0w : i128
    %c1w = arith.shrui %d1c, %w44 : i128
    %d1t = arith.trunci %d1c : i128 to i64
    %n1 = arith.andi %d1t, %m44 : i64
    %d2c = arith.addi %d2, %c1w : i128
    %c2w = arith.shrui %d2c, %w42 : i128
    %d2t = arith.trunci %d2c : i128 to i64
    %n2 = arith.andi %d2t, %m42 : i64
    %cc = arith.trunci %c2w : i128 to i64
    %cc5 = arith.muli %cc, %c5 : i64
    %n0b = arith.addi %n0, %cc5 : i64
    %cr = arith.shrui %n0b, %s44 : i64
    %n0c = arith.andi %n0b, %m44 : i64
    %n1c = arith.addi %n1, %cr : i64
    return %n0c, %n1c, %n2 : i64, i64, i64
  }

  // Full carry of 44/44/42 limbs: h0, h1 < 2^44 and h2 < 2^42 + 2 out.
  func.func private @carry44(%h0: i64, %h1: i64, %h2: i64) -> (i64, i64, i64) {
    %c5 = arith.constant 5 : i64
    %m44 = arith.constant 17592186044415 : i64
    %m42 = arith.constant 4398046511103 : i64
    %s42 = arith.constant 42 : i64
    %s44 = arith.constant 44 : i64
    %a = arith.shrui %h0, %s44 : i64
    %x0 = arith.andi %h0, %m44 : i64
    %y1 = arith.addi %h1, %a : i64
    %b = arith.shrui %y1, %s44 : i64
    %x1 = arith.andi %y1, %m44 : i64
    %y2 = arith.addi %h2, %b : i64
    %c = arith.shrui %y2, %s42 : i64
    %x2 = arith.andi %y2, %m42 : i64
    %c5x = arith.muli %c, %c5 : i64
    %z0 = arith.addi %x0, %c5x : i64
    %d = arith.shrui %z0, %s44 : i64
    %w0 = arith.andi %z0, %m44 : i64
    %z1 = arith.addi %x1, %d : i64
    %e = arith.shrui %z1, %s44 : i64
    %w1 = arith.andi %z1, %m44 : i64
    %w2 = arith.addi %x2, %e : i64
    return %w0, %w1, %w2 : i64, i64, i64
  }

  // Carried 44/44/42 limbs as five 26-bit limbs (bits 26 k .. 26 k + 25;
  // the top limb keeps h2's excess).
  func.func private @to26(%h0: i64, %h1: i64, %h2: i64) -> (i64, i64, i64, i64, i64) {
    %m = arith.constant 67108863 : i64
    %s8 = arith.constant 8 : i64
    %s10 = arith.constant 10 : i64
    %s16 = arith.constant 16 : i64
    %s18 = arith.constant 18 : i64
    %s26 = arith.constant 26 : i64
    %s34 = arith.constant 34 : i64
    %l0 = arith.andi %h0, %m : i64
    %a = arith.shrui %h0, %s26 : i64
    %b = arith.shli %h1, %s18 : i64
    %ab = arith.ori %a, %b : i64
    %l1 = arith.andi %ab, %m : i64
    %c = arith.shrui %h1, %s8 : i64
    %l2 = arith.andi %c, %m : i64
    %d = arith.shrui %h1, %s34 : i64
    %e = arith.shli %h2, %s10 : i64
    %de = arith.ori %d, %e : i64
    %l3 = arith.andi %de, %m : i64
    %l4 = arith.shrui %h2, %s16 : i64
    return %l0, %l1, %l2, %l3, %l4 : i64, i64, i64, i64, i64
  }

  // Five 26-bit-radix limbs (each below 2^62) carried, with the 2^130 = 5
  // fold, into 44/44/42 limbs (h0, h1 < 2^44).
  func.func private @from26(%l0: i64, %l1: i64, %l2: i64, %l3: i64, %l4: i64) -> (i64, i64, i64) {
    %c5 = arith.constant 5 : i64
    %m = arith.constant 67108863 : i64
    %m44 = arith.constant 17592186044415 : i64
    %s8 = arith.constant 8 : i64
    %s16 = arith.constant 16 : i64
    %s26 = arith.constant 26 : i64
    %s34 = arith.constant 34 : i64
    %s44 = arith.constant 44 : i64
    %c0 = arith.shrui %l0, %s26 : i64
    %k0 = arith.andi %l0, %m : i64
    %t1 = arith.addi %l1, %c0 : i64
    %c1 = arith.shrui %t1, %s26 : i64
    %k1 = arith.andi %t1, %m : i64
    %t2 = arith.addi %l2, %c1 : i64
    %c2 = arith.shrui %t2, %s26 : i64
    %k2 = arith.andi %t2, %m : i64
    %t3 = arith.addi %l3, %c2 : i64
    %c3 = arith.shrui %t3, %s26 : i64
    %k3 = arith.andi %t3, %m : i64
    %t4 = arith.addi %l4, %c3 : i64
    %c4 = arith.shrui %t4, %s26 : i64
    %k4 = arith.andi %t4, %m : i64
    %c4x = arith.muli %c4, %c5 : i64
    %u0 = arith.addi %k0, %c4x : i64
    %k1s = arith.shli %k1, %s26 : i64
    %x = arith.addi %u0, %k1s : i64
    %h0 = arith.andi %x, %m44 : i64
    %xc = arith.shrui %x, %s44 : i64
    %k2s = arith.shli %k2, %s8 : i64
    %k3s = arith.shli %k3, %s34 : i64
    %y0 = arith.addi %xc, %k2s : i64
    %y = arith.addi %y0, %k3s : i64
    %h1 = arith.andi %y, %m44 : i64
    %yc = arith.shrui %y, %s44 : i64
    %k4s = arith.shli %k4, %s16 : i64
    %h2 = arith.addi %yc, %k4s : i64
    return %h0, %h1, %h2 : i64, i64, i64
  }

  // r, r^2, r^3, r^4 into @rpow (limb i of r^k at 4 i + 4 - k).
  func.func private @poly_powers(%st: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %r0 = layout.load %st, @poly1305_state::@r0 : !llvm.ptr -> i64
    %r1 = layout.load %st, @poly1305_state::@r1 : !llvm.ptr -> i64
    %r2 = layout.load %st, @poly1305_state::@r2 : !llvm.ptr -> i64
    %q1 = layout.load %st, @poly1305_state::@s1 : !llvm.ptr -> i64
    %q2 = layout.load %st, @poly1305_state::@s2 : !llvm.ptr -> i64
    %rp = layout.addr %st, @poly1305_state::@rpow : !llvm.ptr
    %p:3 = scf.for %k = %c1 to %c5 step %c1 iter_args(%a0 = %r0, %a1 = %r1, %a2 = %r2) -> (i64, i64, i64) : i64 {
      %n:3 = func.call @carry44(%a0, %a1, %a2) : (i64, i64, i64) -> (i64, i64, i64)
      %l:5 = func.call @to26(%n#0, %n#1, %n#2) : (i64, i64, i64) -> (i64, i64, i64, i64, i64)
      %j = arith.subi %c4, %k : i64
      %i1 = arith.addi %j, %c4 : i64
      %i2 = arith.addi %i1, %c4 : i64
      %i3 = arith.addi %i2, %c4 : i64
      %i4 = arith.addi %i3, %c4 : i64
      func.call @put32(%rp, %j, %l#0) : (!llvm.ptr, i64, i64) -> ()
      func.call @put32(%rp, %i1, %l#1) : (!llvm.ptr, i64, i64) -> ()
      func.call @put32(%rp, %i2, %l#2) : (!llvm.ptr, i64, i64) -> ()
      func.call @put32(%rp, %i3, %l#3) : (!llvm.ptr, i64, i64) -> ()
      func.call @put32(%rp, %i4, %l#4) : (!llvm.ptr, i64, i64) -> ()
      %m:3 = func.call @mul44(%n#0, %n#1, %n#2, %r0, %r1, %r2, %q1, %q2) : (i64, i64, i64, i64, i64, i64, i64, i64) -> (i64, i64, i64)
      scf.yield %m#0, %m#1, %m#2 : i64, i64, i64
    }
    layout.store %c1, %st, @poly1305_state::@rpow_ok : i64, !llvm.ptr
    return
  }

  func.func private @put32(%p: !llvm.ptr, %i: i64, %v: i64) {
    %w = arith.trunci %v : i64 to i32
    %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    llvm.store %w, %a : i32, !llvm.ptr
    return
  }

  // Four 16-byte message blocks at %p in 26-bit limbs, block j in lane j,
  // with the 2^128 bit (limb 4, bit 24).
  func.func private @vload4(%p: !llvm.ptr) -> (vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>) attributes {llvm.target_features = #llvm.target_features<["+avx2"]>} {
    %p32 = llvm.getelementptr %p[32] : (!llvm.ptr) -> !llvm.ptr, i8
    %a = llvm.load %p {alignment = 1 : i64} : !llvm.ptr -> vector<4xi64>
    %b = llvm.load %p32 {alignment = 1 : i64} : !llvm.ptr -> vector<4xi64>
    %t0 = vector.shuffle %a, %b [0, 2, 4, 6] : vector<4xi64>, vector<4xi64>
    %t1 = vector.shuffle %a, %b [1, 3, 5, 7] : vector<4xi64>, vector<4xi64>
    %m = arith.constant dense<67108863> : vector<4xi64>
    %s12 = arith.constant dense<12> : vector<4xi64>
    %s14 = arith.constant dense<14> : vector<4xi64>
    %s26 = arith.constant dense<26> : vector<4xi64>
    %s40 = arith.constant dense<40> : vector<4xi64>
    %s52 = arith.constant dense<52> : vector<4xi64>
    %hb = arith.constant dense<16777216> : vector<4xi64>
    %l0 = arith.andi %t0, %m : vector<4xi64>
    %a1 = arith.shrui %t0, %s26 : vector<4xi64>
    %l1 = arith.andi %a1, %m : vector<4xi64>
    %a2 = arith.shrui %t0, %s52 : vector<4xi64>
    %b2 = arith.shli %t1, %s12 : vector<4xi64>
    %c2 = arith.ori %a2, %b2 : vector<4xi64>
    %l2 = arith.andi %c2, %m : vector<4xi64>
    %a3 = arith.shrui %t1, %s14 : vector<4xi64>
    %l3 = arith.andi %a3, %m : vector<4xi64>
    %a4 = arith.shrui %t1, %s40 : vector<4xi64>
    %l4 = arith.ori %a4, %hb : vector<4xi64>
    return %l0, %l1, %l2, %l3, %l4 : vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>
  }

  // h r mod 2^130 - 5 lane by lane in 26-bit limbs (s_i = 5 r_i; every
  // operand below 2^32, so each product is one VPMULUDQ), lazily carried:
  // limbs below 2^26 out except h1 (below 2^26 + 2^10).
  func.func private @vmul(%i0: vector<4xi64>, %i1: vector<4xi64>, %i2: vector<4xi64>, %i3: vector<4xi64>, %i4: vector<4xi64>, %r0: vector<4xi64>, %r1: vector<4xi64>, %r2: vector<4xi64>, %r3: vector<4xi64>, %r4: vector<4xi64>, %s1: vector<4xi64>, %s2: vector<4xi64>, %s3: vector<4xi64>, %s4: vector<4xi64>) -> (vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>) attributes {llvm.target_features = #llvm.target_features<["+avx2"]>} {
    %m = arith.constant dense<67108863> : vector<4xi64>
    %s26 = arith.constant dense<26> : vector<4xi64>
    %v2 = arith.constant dense<2> : vector<4xi64>
    // The limbs are below 2^32 (the bounds above); the masks only tell
    // LLVM so, which then folds them into VPMULUDQ's operand reads.
    %w = arith.constant dense<4294967295> : vector<4xi64>
    %h0 = arith.andi %i0, %w : vector<4xi64>
    %h1 = arith.andi %i1, %w : vector<4xi64>
    %h2 = arith.andi %i2, %w : vector<4xi64>
    %h3 = arith.andi %i3, %w : vector<4xi64>
    %h4 = arith.andi %i4, %w : vector<4xi64>
    %p00 = arith.muli %h0, %r0 : vector<4xi64>
    %p01 = arith.muli %h1, %s4 : vector<4xi64>
    %p02 = arith.muli %h2, %s3 : vector<4xi64>
    %p03 = arith.muli %h3, %s2 : vector<4xi64>
    %p04 = arith.muli %h4, %s1 : vector<4xi64>
    %p10 = arith.muli %h0, %r1 : vector<4xi64>
    %p11 = arith.muli %h1, %r0 : vector<4xi64>
    %p12 = arith.muli %h2, %s4 : vector<4xi64>
    %p13 = arith.muli %h3, %s3 : vector<4xi64>
    %p14 = arith.muli %h4, %s2 : vector<4xi64>
    %p20 = arith.muli %h0, %r2 : vector<4xi64>
    %p21 = arith.muli %h1, %r1 : vector<4xi64>
    %p22 = arith.muli %h2, %r0 : vector<4xi64>
    %p23 = arith.muli %h3, %s4 : vector<4xi64>
    %p24 = arith.muli %h4, %s3 : vector<4xi64>
    %p30 = arith.muli %h0, %r3 : vector<4xi64>
    %p31 = arith.muli %h1, %r2 : vector<4xi64>
    %p32 = arith.muli %h2, %r1 : vector<4xi64>
    %p33 = arith.muli %h3, %r0 : vector<4xi64>
    %p34 = arith.muli %h4, %s4 : vector<4xi64>
    %p40 = arith.muli %h0, %r4 : vector<4xi64>
    %p41 = arith.muli %h1, %r3 : vector<4xi64>
    %p42 = arith.muli %h2, %r2 : vector<4xi64>
    %p43 = arith.muli %h3, %r1 : vector<4xi64>
    %p44 = arith.muli %h4, %r0 : vector<4xi64>
    %d0a = arith.addi %p00, %p01 : vector<4xi64>
    %d0b = arith.addi %p02, %p03 : vector<4xi64>
    %d0c = arith.addi %d0a, %d0b : vector<4xi64>
    %d0 = arith.addi %d0c, %p04 : vector<4xi64>
    %d1a = arith.addi %p10, %p11 : vector<4xi64>
    %d1b = arith.addi %p12, %p13 : vector<4xi64>
    %d1c = arith.addi %d1a, %d1b : vector<4xi64>
    %d1 = arith.addi %d1c, %p14 : vector<4xi64>
    %d2a = arith.addi %p20, %p21 : vector<4xi64>
    %d2b = arith.addi %p22, %p23 : vector<4xi64>
    %d2c = arith.addi %d2a, %d2b : vector<4xi64>
    %d2 = arith.addi %d2c, %p24 : vector<4xi64>
    %d3a = arith.addi %p30, %p31 : vector<4xi64>
    %d3b = arith.addi %p32, %p33 : vector<4xi64>
    %d3c = arith.addi %d3a, %d3b : vector<4xi64>
    %d3 = arith.addi %d3c, %p34 : vector<4xi64>
    %d4a = arith.addi %p40, %p41 : vector<4xi64>
    %d4b = arith.addi %p42, %p43 : vector<4xi64>
    %d4c = arith.addi %d4a, %d4b : vector<4xi64>
    %d4 = arith.addi %d4c, %p44 : vector<4xi64>
    %c0 = arith.shrui %d0, %s26 : vector<4xi64>
    %e1 = arith.addi %d1, %c0 : vector<4xi64>
    %c1 = arith.shrui %e1, %s26 : vector<4xi64>
    %e2 = arith.addi %d2, %c1 : vector<4xi64>
    %c2 = arith.shrui %e2, %s26 : vector<4xi64>
    %e3 = arith.addi %d3, %c2 : vector<4xi64>
    %c3 = arith.shrui %e3, %s26 : vector<4xi64>
    %e4 = arith.addi %d4, %c3 : vector<4xi64>
    // e4 < 2^58, so the carry fits 32 bits (5 c4 is then one VPMULUDQ).
    %c4w = arith.shrui %e4, %s26 : vector<4xi64>
    %c4 = arith.andi %c4w, %w : vector<4xi64>
    %c4s = arith.shli %c4, %v2 : vector<4xi64>
    %c4x = arith.addi %c4s, %c4 : vector<4xi64>
    %k0 = arith.andi %d0, %m : vector<4xi64>
    %g0 = arith.addi %k0, %c4x : vector<4xi64>
    %o0 = arith.andi %g0, %m : vector<4xi64>
    %g0c = arith.shrui %g0, %s26 : vector<4xi64>
    %k1 = arith.andi %e1, %m : vector<4xi64>
    %o1 = arith.addi %k1, %g0c : vector<4xi64>
    %o2 = arith.andi %e2, %m : vector<4xi64>
    %o3 = arith.andi %e3, %m : vector<4xi64>
    %o4 = arith.andi %e4, %m : vector<4xi64>
    return %o0, %o1, %o2, %o3, %o4 : vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>
  }

  // Multipliers of limb i: r^4 in every lane (%fin = 0) or
  // (r^4, r^3, r^2, r^1) lane by lane (%fin = 1); and 5 times them.
  func.func private @rvec(%rp: !llvm.ptr, %i: i64, %fin: i64) -> (vector<4xi64>, vector<4xi64>) attributes {llvm.target_features = #llvm.target_features<["+avx2"]>} {
    %c0 = arith.constant 0 : i64
    %c4 = arith.constant 4 : i64
    %v2 = arith.constant dense<2> : vector<4xi64>
    %o = arith.muli %i, %c4 : i64
    %a = llvm.getelementptr %rp[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %w = llvm.load %a {alignment = 4 : i64} : !llvm.ptr -> vector<4xi32>
    %z = arith.extui %w : vector<4xi32> to vector<4xi64>
    %b = vector.shuffle %z, %z [0, 0, 0, 0] : vector<4xi64>, vector<4xi64>
    %all = arith.cmpi eq, %fin, %c0 : i64
    %r = arith.select %all, %b, %z : vector<4xi64>
    %r4x = arith.shli %r, %v2 : vector<4xi64>
    %s = arith.addi %r4x, %r : vector<4xi64>
    return %r, %s : vector<4xi64>, vector<4xi64>
  }

  // One group of four blocks: (H + M) times r^4 in every lane (%fin = 0)
  // or times (r^4, r^3, r^2, r^1) (%fin = 1, the last group).  Kept out of
  // line so that the multipliers are loaded and zero-extended in the block
  // of their products: the instruction selector then sees every operand
  // below 2^32 and emits one VPMULUDQ per product, where a multiplier
  // hoisted out of the loop reaches it without that knowledge and costs a
  // full 64-bit multiply (three VPMULUDQ).
  func.func private @vstep(%x0: vector<4xi64>, %x1: vector<4xi64>, %x2: vector<4xi64>, %x3: vector<4xi64>, %x4: vector<4xi64>, %p: !llvm.ptr, %rp: !llvm.ptr, %fin: i64 {ring0.static}) -> (vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>) attributes {llvm.target_features = #llvm.target_features<["+avx2"]>, llvm.passthrough = ["noinline"]} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %a0, %b0 = func.call @rvec(%rp, %c0, %fin) : (!llvm.ptr, i64, i64) -> (vector<4xi64>, vector<4xi64>)
    %a1, %b1 = func.call @rvec(%rp, %c1, %fin) : (!llvm.ptr, i64, i64) -> (vector<4xi64>, vector<4xi64>)
    %a2, %b2 = func.call @rvec(%rp, %c2, %fin) : (!llvm.ptr, i64, i64) -> (vector<4xi64>, vector<4xi64>)
    %a3, %b3 = func.call @rvec(%rp, %c3, %fin) : (!llvm.ptr, i64, i64) -> (vector<4xi64>, vector<4xi64>)
    %a4, %b4 = func.call @rvec(%rp, %c4, %fin) : (!llvm.ptr, i64, i64) -> (vector<4xi64>, vector<4xi64>)
    %n:5 = func.call @vload4(%p) : (!llvm.ptr) -> (vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>)
    %y0 = arith.addi %x0, %n#0 : vector<4xi64>
    %y1 = arith.addi %x1, %n#1 : vector<4xi64>
    %y2 = arith.addi %x2, %n#2 : vector<4xi64>
    %y3 = arith.addi %x3, %n#3 : vector<4xi64>
    %y4 = arith.addi %x4, %n#4 : vector<4xi64>
    %z:5 = func.call @vmul(%y0, %y1, %y2, %y3, %y4, %a0, %a1, %a2, %a3, %a4, %b1, %b2, %b3, %b4) : (vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>) -> (vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>)
    return %z#0, %z#1, %z#2, %z#3, %z#4 : vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>
  }

  // Absorbs len bytes (a positive multiple of 64) of message blocks four
  // at a time (Goll and Gueron, "Vectorization of Poly1305 Message
  // Authentication Code", ITNG 2015): lane j carries blocks 4 k + j as
  // H = (H + M) r^4, the running h entering lane 0; the last group's sum
  // is multiplied by (r^4, r^3, r^2, r^1) lane by lane and the lanes are
  // added, which is h r^n + sum m_i r^(n - i).
  func.func private @poly_blocks4(%st: !llvm.ptr, %m: !llvm.ptr, %len: i64) attributes {llvm.target_features = #llvm.target_features<["+avx2"]>} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %ok = layout.load %st, @poly1305_state::@rpow_ok : !llvm.ptr -> i64
    %need = arith.cmpi eq, %ok, %c0 : i64
    scf.if %need {
      func.call @poly_powers(%st) : (!llvm.ptr) -> ()
    }
    %rp = layout.addr %st, @poly1305_state::@rpow : !llvm.ptr
    %h0i = layout.load %st, @poly1305_state::@h0 : !llvm.ptr -> i64
    %h1i = layout.load %st, @poly1305_state::@h1 : !llvm.ptr -> i64
    %h2i = layout.load %st, @poly1305_state::@h2 : !llvm.ptr -> i64
    %hc:3 = func.call @carry44(%h0i, %h1i, %h2i) : (i64, i64, i64) -> (i64, i64, i64)
    %l:5 = func.call @to26(%hc#0, %hc#1, %hc#2) : (i64, i64, i64) -> (i64, i64, i64, i64, i64)
    %zv = arith.constant dense<0> : vector<4xi64>
    %v0 = vector.insert %l#0, %zv [0] : i64 into vector<4xi64>
    %v1 = vector.insert %l#1, %zv [0] : i64 into vector<4xi64>
    %v2 = vector.insert %l#2, %zv [0] : i64 into vector<4xi64>
    %v3 = vector.insert %l#3, %zv [0] : i64 into vector<4xi64>
    %v4 = vector.insert %l#4, %zv [0] : i64 into vector<4xi64>
    %last = arith.subi %len, %c64 : i64
    %h:5 = scf.for %off = %c0 to %last step %c64 iter_args(%x0 = %v0, %x1 = %v1, %x2 = %v2, %x3 = %v3, %x4 = %v4) -> (vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>) : i64 {
      %p = llvm.getelementptr %m[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %z:5 = func.call @vstep(%x0, %x1, %x2, %x3, %x4, %p, %rp, %c0) : (vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>, !llvm.ptr, !llvm.ptr, i64) -> (vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>)
      scf.yield %z#0, %z#1, %z#2, %z#3, %z#4 : vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>
    }
    %pl = llvm.getelementptr %m[%last] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %z:5 = func.call @vstep(%h#0, %h#1, %h#2, %h#3, %h#4, %pl, %rp, %c1) : (vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>, !llvm.ptr, !llvm.ptr, i64) -> (vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>)
    %u0 = vector.reduction <add>, %z#0 : vector<4xi64> into i64
    %u1 = vector.reduction <add>, %z#1 : vector<4xi64> into i64
    %u2 = vector.reduction <add>, %z#2 : vector<4xi64> into i64
    %u3 = vector.reduction <add>, %z#3 : vector<4xi64> into i64
    %u4 = vector.reduction <add>, %z#4 : vector<4xi64> into i64
    %o:3 = func.call @from26(%u0, %u1, %u2, %u3, %u4) : (i64, i64, i64, i64, i64) -> (i64, i64, i64)
    layout.store %o#0, %st, @poly1305_state::@h0 : i64, !llvm.ptr
    layout.store %o#1, %st, @poly1305_state::@h1 : i64, !llvm.ptr
    layout.store %o#2, %st, @poly1305_state::@h2 : i64, !llvm.ptr
    return
  }

  // Whole message blocks: runs of 16 blocks or more go four at a time in
  // AVX2 lanes when the CPU has AVX2 (the lane setup and the final lane
  // combination cost about four blocks), the rest one at a time.
  func.func private @absorb(%st: !llvm.ptr, %m: !llvm.ptr, %len: i64) {
    %c256 = arith.constant 256 : i64
    %m64 = arith.constant -64 : i64
    %hib = arith.constant 1099511627776 : i64
    %long = arith.cmpi uge, %len, %c256 : i64
    %vec = scf.if %long -> (i64) {
      %avx = func.call @crypto_avx2() : () -> i1
      %v = scf.if %avx -> (i64) {
        %n = arith.andi %len, %m64 : i64
        func.call @poly_blocks4(%st, %m, %n) : (!llvm.ptr, !llvm.ptr, i64) -> ()
        scf.yield %n : i64
      } else {
        %z = arith.constant 0 : i64
        scf.yield %z : i64
      }
      scf.yield %v : i64
    } else {
      %z = arith.constant 0 : i64
      scf.yield %z : i64
    }
    %rest = arith.subi %len, %vec : i64
    %p = llvm.getelementptr %m[%vec] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    func.call @poly_blocks(%st, %p, %rest, %hib) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
    return
  }

  func.func @poly1305_update(%st: !llvm.ptr, %m: !llvm.ptr, %len: i64) {
    %c0 = arith.constant 0 : i64
    %c16 = arith.constant 16 : i64
    %hib = arith.constant 1099511627776 : i64
    %buf = layout.addr %st, @poly1305_state::@block : !llvm.ptr
    %pend = layout.load %st, @poly1305_state::@pending : !llvm.ptr -> i64
    %haspend = arith.cmpi ne, %pend, %c0 : i64
    // Top up a pending partial block first.
    %used, %npend = scf.if %haspend -> (i64, i64) {
      %room = arith.subi %c16, %pend : i64
      %lt = arith.cmpi ult, %len, %room : i64
      %take = arith.select %lt, %len, %room : i64
      %dst = llvm.getelementptr %buf[%pend] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      "llvm.intr.memcpy"(%dst, %m, %take) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
      %np = arith.addi %pend, %take : i64
      %fullb = arith.cmpi eq, %np, %c16 : i64
      %np2 = scf.if %fullb -> (i64) {
        func.call @poly_blocks(%st, %buf, %c16, %hib) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
        scf.yield %c0 : i64
      } else {
        scf.yield %np : i64
      }
      scf.yield %take, %np2 : i64, i64
    } else {
      scf.yield %c0, %c0 : i64, i64
    }
    %rest = arith.subi %len, %used : i64
    %mp = llvm.getelementptr %m[%used] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %m16 = arith.constant -16 : i64
    %whole = arith.andi %rest, %m16 : i64
    func.call @absorb(%st, %mp, %whole) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %tail = arith.subi %rest, %whole : i64
    %hastail = arith.cmpi ne, %tail, %c0 : i64
    %fpend = scf.if %hastail -> (i64) {
      %src = llvm.getelementptr %mp[%whole] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      "llvm.intr.memcpy"(%buf, %src, %tail) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
      scf.yield %tail : i64
    } else {
      scf.yield %npend : i64
    }
    layout.store %fpend, %st, @poly1305_state::@pending : i64, !llvm.ptr
    return
  }

  func.func @poly1305_pad16(%st: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c16 = arith.constant 16 : i64
    %hib = arith.constant 1099511627776 : i64
    %buf = layout.addr %st, @poly1305_state::@block : !llvm.ptr
    %pend = layout.load %st, @poly1305_state::@pending : !llvm.ptr -> i64
    %has = arith.cmpi ne, %pend, %c0 : i64
    scf.if %has {
      %z = arith.constant 0 : i8
      %dst = llvm.getelementptr %buf[%pend] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %n = arith.subi %c16, %pend : i64
      "llvm.intr.memset"(%dst, %z, %n) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
      func.call @poly_blocks(%st, %buf, %c16, %hib) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
      layout.store %c0, %st, @poly1305_state::@pending : i64, !llvm.ptr
    }
    return
  }

  func.func @poly1305_final(%st: !llvm.ptr, %tag: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %c16 = arith.constant 16 : i64
    %buf = layout.addr %st, @poly1305_state::@block : !llvm.ptr
    %pend = layout.load %st, @poly1305_state::@pending : !llvm.ptr -> i64
    %has = arith.cmpi ne, %pend, %c0 : i64
    scf.if %has {
      // Final partial block: append 0x01, zero-fill, no 2^128 bit.
      %b1 = arith.constant 1 : i8
      %z = arith.constant 0 : i8
      %one = llvm.getelementptr %buf[%pend] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %b1, %one : i8, !llvm.ptr
      %np = arith.addi %pend, %c1 : i64
      %dst = llvm.getelementptr %buf[%np] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %n = arith.subi %c16, %np : i64
      "llvm.intr.memset"(%dst, %z, %n) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
      func.call @poly_blocks(%st, %buf, %c16, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
    }
    %h0 = layout.load %st, @poly1305_state::@h0 : !llvm.ptr -> i64
    %h1 = layout.load %st, @poly1305_state::@h1 : !llvm.ptr -> i64
    %h2 = layout.load %st, @poly1305_state::@h2 : !llvm.ptr -> i64
    %t0 = layout.load %st, @poly1305_state::@pad0 : !llvm.ptr -> i64
    %t1 = layout.load %st, @poly1305_state::@pad1 : !llvm.ptr -> i64
    %m44 = arith.constant 17592186044415 : i64
    %m42 = arith.constant 4398046511103 : i64
    %s20 = arith.constant 20 : i64
    %s24 = arith.constant 24 : i64
    %s42 = arith.constant 42 : i64
    %s44 = arith.constant 44 : i64
    %s63 = arith.constant 63 : i64
    // Full carry propagation (twice through the 2^130 = 5 wrap).
    %a1 = arith.shrui %h1, %s44 : i64
    %b1 = arith.andi %h1, %m44 : i64
    %b2a = arith.addi %h2, %a1 : i64
    %a2 = arith.shrui %b2a, %s42 : i64
    %b2 = arith.andi %b2a, %m42 : i64
    %a2x = arith.muli %a2, %c5 : i64
    %b0a = arith.addi %h0, %a2x : i64
    %a0 = arith.shrui %b0a, %s44 : i64
    %b0 = arith.andi %b0a, %m44 : i64
    %e1a = arith.addi %b1, %a0 : i64
    %f1 = arith.shrui %e1a, %s44 : i64
    %e1 = arith.andi %e1a, %m44 : i64
    %e2a = arith.addi %b2, %f1 : i64
    %f2 = arith.shrui %e2a, %s42 : i64
    %e2 = arith.andi %e2a, %m42 : i64
    %f2x = arith.muli %f2, %c5 : i64
    %e0a = arith.addi %b0, %f2x : i64
    %f0 = arith.shrui %e0a, %s44 : i64
    %e0 = arith.andi %e0a, %m44 : i64
    %k1 = arith.addi %e1, %f0 : i64
    // g = h + 5 - 2^130; keep g when it did not underflow.
    %g0a = arith.addi %e0, %c5 : i64
    %gc0 = arith.shrui %g0a, %s44 : i64
    %g0 = arith.andi %g0a, %m44 : i64
    %g1a = arith.addi %k1, %gc0 : i64
    %gc1 = arith.shrui %g1a, %s44 : i64
    %g1 = arith.andi %g1a, %m44 : i64
    %g2a = arith.addi %e2, %gc1 : i64
    %two42 = arith.constant 4398046511104 : i64
    %g2 = arith.subi %g2a, %two42 : i64
    %signr = arith.shrui %g2, %s63 : i64
    %sign = native.value_barrier %signr : i64
    %mask = arith.subi %sign, %c1 : i64
    %all = arith.constant -1 : i64
    %inv = arith.xori %mask, %all : i64
    %g0m = arith.andi %g0, %mask : i64
    %g1m = arith.andi %g1, %mask : i64
    %g2m = arith.andi %g2, %mask : i64
    %h0m = arith.andi %e0, %inv : i64
    %h1m = arith.andi %k1, %inv : i64
    %h2m = arith.andi %e2, %inv : i64
    %u0 = arith.ori %h0m, %g0m : i64
    %u1 = arith.ori %h1m, %g1m : i64
    %u2 = arith.ori %h2m, %g2m : i64
    // h += s (mod 2^128).
    %p0 = arith.andi %t0, %m44 : i64
    %v0a = arith.addi %u0, %p0 : i64
    %vc0 = arith.shrui %v0a, %s44 : i64
    %v0 = arith.andi %v0a, %m44 : i64
    %pa = arith.shrui %t0, %s44 : i64
    %pb = arith.shli %t1, %s20 : i64
    %pab = arith.ori %pa, %pb : i64
    %p1 = arith.andi %pab, %m44 : i64
    %v1a = arith.addi %u1, %p1 : i64
    %v1b = arith.addi %v1a, %vc0 : i64
    %vc1 = arith.shrui %v1b, %s44 : i64
    %v1 = arith.andi %v1b, %m44 : i64
    %pc = arith.shrui %t1, %s24 : i64
    %p2 = arith.andi %pc, %m42 : i64
    %v2a = arith.addi %u2, %p2 : i64
    %v2b = arith.addi %v2a, %vc1 : i64
    %v2 = arith.andi %v2b, %m42 : i64
    %v1s = arith.shli %v1, %s44 : i64
    %o0 = arith.ori %v0, %v1s : i64
    %v1r = arith.shrui %v1, %s20 : i64
    %v2s = arith.shli %v2, %s24 : i64
    %o1 = arith.ori %v1r, %v2s : i64
    %tag1 = llvm.getelementptr %tag[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %o0, %tag {alignment = 1 : i64} : i64, !llvm.ptr
    llvm.store %o1, %tag1 {alignment = 1 : i64} : i64, !llvm.ptr
    %sz = layout.size @poly1305_state
    llvm.call @ct_wipe(%st, %sz) : (!llvm.ptr, i64) -> ()
    return
  }
}
